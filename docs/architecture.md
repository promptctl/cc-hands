# Architecture

`hands` is one Python process, run in a terminal, built from four packages in a strict
downhill order: `daemon` → `voice` → `sessions` → `core`. Every decision below serves
one of the nine needs in [needs.md](needs.md); the work that delivers it is planned in
[features.md](features.md). The catalogue of what goes wrong, and the rule each entry
produced, is [failure-modes.md](failure-modes.md).

The design has one organizing idea, functional core and imperative shell:
**the pure core decides, the edges act, and every
fact has one home.** State, events, and effects are typed unions. The reducer that turns
an event into new state and a list of effects has no I/O, so every lifecycle transition
is a unit test with no mocks. The adapters that perform the effects are thin, and there
is exactly one of each: one replies to blocked hooks, one owns the speaker, and one -
once it is built - types into sessions, through the fritter that wrapped them.

## Shape

```
                                  hands daemon
 ┌───────────────────────────────────────────────────────────────────────────────┐
 │  voice                                                                        │
 │  mic ─► gate ─► Whisper (MLX)       ─► LLM ─► pocket-tts ─► speakers          │
 │         ▲                        ▲  │        ▲                                │
 │   gate triggers           notes, │  │ tool   │ system speech                  │
 │   terminal · push-to-talk narrate│  │ calls  │ (straight to TTS)              │
 │   button · phone · wake word     │  ▼        │                                │
 │  ───────────────────────────────────────────────────────────────────────────  │
 │  sessions                  ┌──────────────────┐                               │
 │  hook socket · session     │  core (pure)     │  procs                        │
 │  files · JSONL tail · git  │  types · reducer │  audit log                    │
 │                            │  steps · policy  │                               │
 │                            └──────────────────┘                               │
 └────────▲──────────────────────────────────────────────┬───────────────────────┘
          │ hook spool                                    │ hook replies · fritter sockets
          │                                               ▼
       target Claude Code sessions (any terminal, started any way)
```

The audio leg on the left is the Pipecat pipeline the spike already runs. The
Claude Code leg on the right is the sessions package. They meet only through `core`'s
types: hook events enter the pipeline as frames, and the pipeline's tools call the
sessions API.

## Packages and the direction of dependency

**`core`** holds the domain: the state types, the reducer, the step recognisers, the
spoken-form transform, the summary tree, the attention policy, and the coalescing of
pending speech. It imports the standard library and nothing else. A test asserts that:
`core` must not import `pipecat`, `subprocess`, `socket`, or `asyncio` streams. That
test is what makes `[LAW:effects-at-boundaries]` a property of the package rather than
a habit of its authors. Everything in `core` can be exercised with plain values and no
mocks.

**`sessions`** is every edge on the Claude Code side: the spool the plugin's hooks
write, the session files kept from it, Claude Code's own status files, the JSONL tail, the git delta reader, the
process-liveness check, the audit log, and the wire proxy the brain reaches
the API through, which passes every byte unchanged and reads a
copy into `core.wire`'s typed events, one `Exchanged` audit line per request. The brain is
given the proxy as its HTTPS proxy (`HTTPS_PROXY`, set in fritter's tap's mark so what the
brain runs gets hands' own values back) and the proxy's trust file as `NODE_EXTRA_CA_CERTS`,
and no `ANTHROPIC_BASE_URL`: it reaches `https://api.anthropic.com` as Claude Code reaches
Anthropic's own API, so it behaves first-party (its main turns carry `cc_prompt_id`). The proxy ends that TLS itself, inside hands' process, with a certificate
for the API's host signed by an authority it mints as it starts (`sessions/authority.py`),
and serves the requests inside it with the same handler as a request to its own origin
(`sessions/connect.py`); a CONNECT to any other host is tunnelled, and a request in absolute
form for any origin but `https://api.anthropic.com` relayed, each reached as hands' environment says, read as Python's urllib reads it: through
its outer proxy, unless its `no_proxy` names the host. Every request the proxy is sent needs the run's credential as its
Proxy-Authorization, which the brain sends from its proxy url's userinfo; hands' side questions post to the proxy's
origin presenting it. The brain's MCP server and hooks' listener are on loopback, which its
`NO_PROXY` names, so they are reached directly. `hands login` and the `claude auth status`
the start asks run while no proxy may, in hands' environment as it stands. The
working sessions' exchanges reach the same observer by another path, the tap
(`sessions/tap.py`): each session's fritter is its proxy, forwards its requests to the API it
still names, and copies each exchange to `<hands home>/wire.sock`, read into the same values, so a session
never waits on the daemon and has no route through it. The one
listener joined to it (the brain's stage, with the keeper of the brain's context) routes
each request: sent with the changes hands makes to it (none, hands' tail appended to its
newest message, old tool results as one line each, a compaction's prompt replaced), or
answered by hands without reaching the API. It
parses hook input once at the socket into a `HookEvent` and rejects anything it does
not recognise with a logged error and a non-2xx reply `[LAW:parse-dont-validate]`. It
exposes two things upward: an async stream of events, and a small API the tools call.

**`voice`** is every edge on the audio side: the Pipecat pipeline, the gate and the
edges that drive it, the audio transport, the STT, LLM, and TTS services, and the tool
functions. It consumes the sessions event stream and turns each event into one of the
three speech channels below. It never imports from `daemon`.

**`daemon`** is the composition root: it parses the config file into a frozen
`Config`, builds the sessions package and the voice package from it, runs both under
one supervisor, publishes the heartbeat, and provides the `hands` CLI. Only `daemon`
reads the config file `[LAW:one-source-of-truth]`, and the environment is read only
where a process starts: the daemon; the two modules of `sessions` that Claude Code
runs as a process of its own, the attention tool; and `brain.pane`,
the process the brain's tmux pane runs. Every other module is handed what it needs from
it (`tests/test_environment.py`).

The arrows point one way and never loop `[LAW:one-way-deps]`. When a lower package
seems to need something from a higher one, the missing thing is a type that belongs in
`core`.

## The types are the design

These unions are the seams. They are given here as Python because the doc that
describes them in words would drift from the code that defines them, and the code is
the map the type checker redraws on every run `[LAW:types-are-the-program]`.

```python
SessionId = NewType("SessionId", str)
Uuid      = NewType("Uuid", str)            # a JSONL record id
SummaryTreeId = NewType("SummaryTreeId", str)
SegmentId   = NewType("SegmentId", str)
Instant   = float                           # monotonic seconds

# What a session's hooks name at SessionStart. The name is not here: it is the newest
# custom-title record in the transcript, read when a listing needs it.
@dataclass(frozen=True)
class Membership:
    id: SessionId
    pid: int                  # the hook script's parent, which is the claude process
    cwd: Path
    transcript: Path          # the JSONL, from the hook payload
    fritter: Path | None      # the socket to type into it; None if nobody wrapped it

@dataclass(frozen=True)
class Session:
    membership: Membership
    state: SessionState       # what Claude Code says it is doing
    mode: PermissionMode      # from each hook payload that carries it
    turn: Turn                # which turn it is, as hooks and records say
    dialog: Held | None       # the dialog it is at, as its hooks say; an idle ends it
    background: frozenset[AgentId]  # subagents it started in the background, launched and not reported back

# An ended session has no status, turn, or dialog: its last turn was told and its held
# hook let go as it ended. It starts again as a new Session.
@dataclass(frozen=True)
class Gone:      membership: Membership
Known = Session | Gone        # what the registry holds per session

# Only a status read moves a session between these: whether it runs is Claude Code's
# word, never inferred from a hook or a record. Its busy also covers a subagent working
# in the background, so busy with no turn open and a subagent out is read as
# delegating(session): at its prompt. Its idle says no subagent is out.
SessionState = Unreported | Idle | Running
@dataclass(frozen=True)
class Unreported: prompted: Instant | None  # its process's first prompt, from which a status is owed
@dataclass(frozen=True)
class Idle:      status: Idle | Shell; stamp: Stamp; after: PromptId | None  # one idle period; Shell: a background shell runs
@dataclass(frozen=True)
class Running:   status: Busy | Waiting | Unknown; stamp: Stamp; idled: Stamp

# Each fact about the turn lives on the phase it is true in.
Turn = Opened | Untold | Told
@dataclass(frozen=True)
class Opened:    turn: PromptId; others: frozenset[PromptId]; queued: bool
@dataclass(frozen=True)
class Untold:    turn: PromptId; others: frozenset[PromptId]; by: Stamp
@dataclass(frozen=True)
class Told:      turn: PromptId | None; others: frozenset[PromptId]

@dataclass(frozen=True)
class Held:
    on: Blocker
    request: RequestId                    # the hook waiting for a reply

# Everything Claude Code stops for arrives through the same PermissionRequest hook.
Blocker = Permission | Question | Plan
@dataclass(frozen=True)
class Permission: tool: str; input: Mapping[str, object]; suggestions: Sequence[object]
@dataclass(frozen=True)
class Question:   questions: Sequence[AskedQuestion]
@dataclass(frozen=True)
class Plan:       text: str             # a finished ExitPlanMode is PlanApproved: its input no longer carries the plan

# What is typed into a session. The variant decides the escaping,
# so there is no "if it starts with a slash" anywhere: Text always escapes a leading sigil,
# Command never does, Key is a named chord and carries no text at all.
Input = Text | Command | Key
Keystroke = Literal["escape", "enter", "ctrl_c", "ctrl_u", "up", "down", "tab", "shift_tab"]

# The reducer's whole vocabulary of effects. Adapters perform these and nothing else.
Effect = Reply | Type | Speak | Narrate | Play | Summarise | Snapshot | Audit
@dataclass(frozen=True)
class Reply:    request: RequestId; reply: HookReply
@dataclass(frozen=True)
class Type:     session: SessionId; writer: Fritter | Pane; input: Input  # through fritter, or tmux into its pane
@dataclass(frozen=True)
class Speak:    text: str; priority: Priority                # straight to TTS
@dataclass(frozen=True)
class Narrate:  event: SummaryTree; priority: Priority         # the brain, a turn of its own
@dataclass(frozen=True)
class Play:     narration: SummaryTreeId; segment: SegmentId   # straight to TTS, bookmarked
@dataclass(frozen=True)
class Summarise: narration: SummaryTreeId; steps: Sequence[Step]; expand: SegmentId | None
@dataclass(frozen=True)
class Snapshot: session: SessionId; cwd: Path                # where the turn's repository stands as it opens
@dataclass(frozen=True)
class Compare:  session: SessionId; again: bool               # what it changed, read when the turn stops
@dataclass(frozen=True)
class Audit:    record: AuditRecord

Priority = Literal["blocking", "result", "fyi"]

# A narration is a tree of spoken segments. The top level plays first; each segment
# opens into children, and every segment names the records it summarises, so
# "that part" and "more on that" are lookups.
@dataclass(frozen=True)
class Segment:
    id: SegmentId
    kind: Literal["headline", "question", "section", "detail"]
    spoken: str                     # already in spoken form; goes straight to TTS
    refs: Sequence[Uuid]            # the records this segment summarises
    children: Sequence[SegmentId]   # empty until built, on request or ahead of time

@dataclass(frozen=True)
class SummaryTree:
    id: SummaryTreeId
    session: SessionId
    title: str
    kind: Literal["stop", "progress", "blocked", "subagent", "idle", "gone"]
    top: Sequence[SegmentId]        # headline, then questions, then sections
    segments: Mapping[SegmentId, Segment]

# Where playback is, and where it was when the user barged in. Resume pops the stack.
@dataclass(frozen=True)
class Bookmark: narration: SummaryTreeId; segment: SegmentId
@dataclass(frozen=True)
class Playback:
    playing: Bookmark | None
    interrupted: Sequence[Bookmark]  # most recent last

Draft = NoDraft | Staged
@dataclass(frozen=True)
class Staged:   text: str; resolutions: Sequence[Resolution]
```

The block above is the target. `hands.core.effects` defines less today:
`Effect = Audit | Reply | Heard | Story | Repository`, where `Heard = Narrate | Progress | Tell` carries
permission requests, a turn's settled progress, and what a session's hook said happened, and `Story = Summarise | SessionGone` carries
finished turns and sessions gone. Today's `Summarise` holds a session, the prompt id of
the turn that ended, and the reply its `Stop` hook carried, not a narration id and steps. `Type`, `Play`, and `Snapshot`,
and the segment, narration, and playback types, are planned.

Two things are deliberately absent. There is no `Session.last_seen` timestamp,
because silence measures nothing; liveness is the pid. And there is no queue of unsent
inputs, because Claude Code has its own input queue and the daemon must not keep a
second one `[LAW:one-source-of-truth]`.

## The reducer and its effects

```
reduce(state: Registry, event: Event) -> tuple[Registry, list[Effect]]
```

`Event` is the union of parsed hook events, steps from the transcript tail, tool calls
from the brain, ticks from the one clock, results of `Summarise` and `Snapshot`,
playback reports from the output transport, and liveness reports. The reducer is a
pure function `[LAW:effects-at-boundaries]`: it never reads a file, checks a process,
or looks at a clock. When it needs the time it has already been handed one in a
`Tick`. When it needs a summary it emits `Summarise` and receives the segments back as
an event. Today nothing comes back: `Summarise` is emitted for a live session's `Stop`,
for an interrupt, and for a turn that a prompt naming another turn finds still running,
and the narrator reads the turn and hands it to the brain to say, without returning
to the reducer.

The adapters live in `sessions` and `voice` and each performs one effect kind: `Reply`
writes to the waiting hook's FIFO, `Speak` becomes a Pipecat `TTSSpeakFrame`,
`Narrate` becomes a `Narrated` frame the brain's stage takes as a turn of its own, `Play` sends a segment to TTS
through the player, `Summarise` hands the turn to the brain, `Snapshot` records or diffs the
target's git state, `Audit` appends one JSONL line. An
adapter that fails raises; the supervisor logs it and the failure is spoken through
the system channel. Nothing is retried silently and nothing falls back
`[LAW:no-silent-failure]`.

That block is the design, not the code. `core/effects.py` has six of those eight today -
`Audit`, `Reply`, `Type`, `Narrate`, `Summarise`, `Snapshot` - plus
`SessionGone` and `Compare`, which the block above leaves out. `Play` is unbuilt, and no
effect speaks: hands' own facts reach TTS through the system channel (`hands.voice.system`). `Input` is
`Text` alone so far; `Command` and `Key` are `hands-keyboard-gxr.i5n`. `Type` is emitted by
`core.drafts.decide` for a send rather than by `reduce`, and `Sessions.draft` performs it:
the draft leaves the registry the moment the send is decided, so it is sent at most once,
and the send's answer is whether its writer typed it.

Because every transition is `reduce` on values, the test suite for the session
lifecycle is a table: state before, event, state after, effects. There is no pipeline,
no socket, and no keyboard in those tests.

## Time has named owners

Correctness never depends on incidental ordering `[LAW:no-ambient-temporal-coupling]`.
Each timing fact has one owner.

| What must be ordered | Owner |
|---|---|
| When a user turn starts and ends | the gate, through its state |
| Which utterance plays next, and that two never overlap | Pipecat's output transport |
| Where a narration resumes after the user barges in | the player's bookmark stack, from the segment the output transport was playing |
| That a session's end is heard after its last turn | the story queue: `Summarise` and `SessionGone` wait in one queue, and the narrator tells each in turn |
| When a burst of a session's progress has settled | the reducer, driven by one `Tick` source |
| Whether text typed mid-turn is queued or lost | Claude Code's own input queue, measured to queue it |
| When the daemon is up, and restarting it | the user, with `hands run` in a terminal |

Time is data. A single ticker sends `Tick(now)` once a second, and the reducer compares
it with when a burst of progress settles; the ticker's period only bounds how late that
is heard, and no correctness property depends on a `sleep`.

A request a session asks is held with no deadline of hands' own: it waits on the user as
its dialog on the screen does. `hands.sessions.hookconfig` declares the
`PermissionRequest` hook's timeout in the plugin's `hooks/hooks.json`, a day
`[LAW:single-enforcer]`. Should Claude Code kill the hook, at the end of that day or at an
Esc, the hook says so in the spool as it goes, which ends the wait, and the request is left
to its dialog. The brain's own dialog is one nobody sees, so the brain
alone denies a request of its own 5 seconds before its hook's day ends, which reaches
Claude Code before the kill.

Claude Code queues messages submitted while a turn is running and shows them with
"Press up to edit queued messages". Text pasted into a working
session and submitted lands in that queue and runs when the turn ends, so a send to a
working target is an ordinary send and the daemon holds nothing. A permission dialog
is the exception: it swallows pasted text and takes the Enter as "Yes". So when the
drafts are sent, a send to a session whose status says `waiting` is refused, the draft
stays staged, and the user hears why.

The workspace-trust dialog swallows a paste the same way, and needs
no rule of its own: Claude Code runs no hook until a startup dialog is answered, so a
session at one has no membership and nothing can be sent to it (`hands-harness-5nb.xw8`).

### Typing into a session

A session is typed into through **fritter** (`fritter/`), which runs its `claude` on a
pseudo-terminal and listens on a unix socket beside it. A wrapper and not synthetic key
events, because a keyboard types into whatever has focus, and the requirement is a
session driven with the display asleep: no window, no grant, no focus.

fritter publishes its socket's address to the process it wrapped in `FRITTER_SOCKET`.
The hook runs as a child of that process and inherits it, so the address reaches
`Membership.fritter` without either side deriving a path from a pid. A session started
outside fritter has no address. If it is in front of a tmux pane, tmux types into that pane
instead (`hands.sessions.tmux.typed`): what is pasted, bracketed, and the Return, in one tmux
command list, so they land together or not at all. A session in no pane, or behind another
program in one (stopped, inside an editor or ssh, or started from inside another session), is
refused by name rather than typed into whatever has the pane's keys. Which writer a session gets
is `core.reach.writer`, from its membership and the pane in front of it (`core.tmux.keyboard_of`),
which `Sessions` reads just before deciding; fritter wins whenever there is one. Nobody has to remember to wrap one: `hands install-fritter` puts a `claude`
in `<hands home>/bin` that runs every interactive claude under fritter, and runs a pipe, a
script, a subcommand, or `claude -p` as the real claude with no address (`hands.sessions.wrapper`). Inheritance also hands the address to a session started from inside a
wrapped one, so an address alone does not say which session it reaches: every request
names the session's `Membership.pid`, and fritter refuses one that is not the process it
wrapped.

A send is typing: the text, pasted, and Return, in one write, as someone at the keyboard
would type it. hands decides *whether* a session may be written to, from state fritter
cannot see, and what a leading `/` means is `Input`'s business; fritter types the text it
is given. Text the person at the keyboard had half-written stays in front of it, as it
would under their own paste.

`fritter/README.md` holds the protocol and what was measured.

## Three ways to reach the ear

Every event that reaches the pipeline takes one of three routes, and the route is
chosen by a table, not by code that looks at the event `[LAW:dataflow-not-control-flow]`.

- **Speak.** Text goes straight to TTS as a `TTSSpeakFrame`. No model call, no
  interpretation, no latency beyond synthesis. Used for facts a template can say:
  "auth-refactor finished", "cc-hands is gone, its
  terminal closed", "the language model is unreachable". This channel is also how the
  daemon reports its own failures, which is why it must not depend on the LLM.
- **Play.** A narration's segments go to TTS one at a time through the player,
  already in spoken form. There is no model call at playback, because the
  summariser did that work first. The player knows which segment is on the speaker,
  so an interruption leaves a bookmark. Used for
  a turn's results, progress while a session works, and a subagent's report.
- **Narrate.** The event is handed to the brain as a turn of its own. The model
  interprets and speaks. Used when the content is a conversation turn: a permission
  request, a question from `AskUserQuestion`, a plan.

What the brain is to know and not say needs no route: the tail of its next request
says how the sessions stand.

Today no table chooses; two queues stand in for it. `Heard` carries permission
requests as `Narrate`,
relayed as soon as the reducer emits them. Relayed is not heard: everything hands says
unprompted of the sessions reaches the floor (`voice/floor.py`) ahead
of the user aggregator as a value, a `Pending` (`core/pending.py`), not yet a frame. From the
press that opens the user's turn until that turn is sent it waits there and follows the user's
words; what arrives with no turn open is let go at once, the same way. Either way the floor
makes frames of it only as it lets it go, after `coalesce` (below), which says for each thing
it tells where each thing it holds stood, so what it drops is known by none naming it.

Each thing a session gives hands to say unasked is one `utterance` wide event
(`voice/utterance.py`), opened as the relay or the narrator hears it and emitted at its fate:
`noted` (the route, the delivery, or a turn or burst with nothing new kept it from being said),
`dropped` (no longer so by the time it was to be told: out of date as the floor let it go, or
progress of a turn that ended before its summary), `silent` (handed on and nothing of it
played), `played`, or `barged_in`. Its facts are what was
heard and from which session, what decided its route, how long the floor held it (`held_ms`),
what it was told as and how many things heard were folded into that telling, and
`first_audio_ms`, from heard to the first audio the speaker wrote of it. The last three fates
are read off the output transport by the `Audible` observer: what says an utterance is sent
between an `Uttering` frame, dropped by a barge-in with the words it leads, and an `Uttered`
frame, kept through one, so every utterance handed on reaches the output transport closed, in
order with its audio. The brain's stage sends them around what it takes from hands' queue, leads
what its turn still has to say with an uninterruptible `Resumed` after a barge-in the turn goes
on through, and fails each utterance of a telling the brain failed; the brain's turn telling an
utterance is its child, in its trace.
`Story` carries finished turns and sessions gone in one ordered
queue, because an end spoken at once was heard before the last turn it ended. Every
finished turn is read once into a `News` (`voice/narrator.py`, `recount`): the session's last
words, what its record adds, and what it is waiting on. `speech.told` is the one place it
becomes what the model is handed, under the session's name as it is when told, for the model
to say in its own words. How that one summary reaches the user is its `Delivery`: as a turn of the brain's own,
a `Narrated` frame, when finished turns are set to be told, briefly or in full, or when the session is
watched (`Spoken`); otherwise it is held (`Withheld`, saying why) and `tell_turn` hands it
to the model when the user asks. Each session's last summary is held in `HeldSummaries` either
way, as its `News`, and its utterance names its delivery. Nothing of a turn is said as
written past the model, and nothing is said of a session that sits at its prompt.
A mode change is never said: the tail of the brain's next request says the mode. Each session has an overlay, `normal`, `watched`, or `muted`, one file per
session under `~/.hands/overlays` (`hands/core/attention.py`), which the narrator reads at
every finished turn. What hands says unprompted is one control, `Attention`
(`hands/core/attention.py`), kept in `~/.hands/attention.json` as only the kinds the user set,
so a kind never set follows its default: a level for each kind it
says unasked — finished turns, the focused session's progress, a session ending — and
do not disturb, which holds all of them without touching their levels. `delivery`, `progress_route`,
and `ended_route` are the tables over it and the overlay; a muted session's turn is held
whatever is set, until the user asks for it through `tell_turn`. The user sets the overlay
by voice with `set_overlay`, and what is said unprompted with `attention` or
`/hands:attention`. A muted session's permission requests,
questions, and plans are still narrated: the session waits on each until it is answered. Progress has its row of the table today, `attention.progress_route` over what
is set, the focus, and the overlay (see "Streaming"); the player and the table over every other event kind
below are planned.

The routing table is a value in `core`:

```python
Route = Literal["speak", "play", "narrate", "note", "drop"]
DEFAULT_POLICY: Mapping[EventKind, Route] = {
    "stop": "play", "progress": "note", "blocked": "narrate", "subagent_stop": "note",
    "gone": "speak", "session_start": "note", ...
}
```

The per-session overlay is a second table over the first: a muted session's `play`
becomes `note`, and its `narrate` stays, since a session that asks needs an answer. Adding a new event kind is a new row, and adding an overlay
value is a new column `[LAW:one-type-per-behavior]`.

Pending speech is ordered as the floor lets it go, and nothing starts while push-to-talk is
down. `coalesce` (`core/pending.py`) is pure: it drops what is no longer so, read off the
live sessions as the floor lets go: a request answered at the keyboard while the user talked,
by the held dialog's request id, and progress of a turn that
ended meanwhile, whether or not its ending was told; it folds one session's
finished turns into one `Finished` where the first stood, whose headline covers them all
("finished 3 turns") and whose tellings keep their narration parts and so their record ids,
so three `Stop`s that arrived while the user was talking start with one sentence, not three, and
a turn that could not be read stays between the turns it came between, and a turn told again as it
went on past its `Stop` is still one turn; and it orders the
rest `known` (notes and the briefing, never spoken) before `blocking` (what a session asks)
before `result` (finished turns) before `fyi` (a session gone), arrival order within each.
A session's own story keeps the order it happened in: what it told before something sooner
is told with that sooner thing, so its next turn's request is never heard ahead of the turn
before it. A folded telling shares one `REPLY_SHOWN` bound among its turns. A `Pending`'s priority is read off its variant, never stored beside it. This
queue is not the player's bookmarks: resuming replays a bookmarked sentence and never
re-enqueues a telling. Each item is a transition, never a state, so nothing is announced
twice `[LAW:one-source-of-truth]`: a request is narrated by its
request id, which the daemon mints per hook delivery, so a second delivery is a second request; a turn's `Summarise` asks the
tail only for the records it has not told. The same event heard twice is said once
(`tests/test_reducer.py`).

## Hooks carry the moment; the transcript carries the record

Hooks say when things happen: a session starts, a prompt is submitted, a turn stops, a
permission is needed, a line of Claude's text is ready. They fire at the moment, and
the blocking one is the only way to answer a permission. What a turn did, with the
record id of each step, is in the transcript, which Claude Code appends to while the
turn runs, so the daemon tails it rather than hooking every tool call. Every hook
input carries `session_id`, `transcript_path`, `cwd`, and `hook_event_name`. Of the
events hands subscribes to, `UserPromptSubmit`, `Stop`, `PermissionRequest`,
`PostToolUse`, and `PostToolUseFailure` carry `permission_mode` as well, and `SessionStart`, `Notification`, and
`SessionEnd` do not. That mode is the session's mode: each
hook that carries one sets it, `list_sessions` says it, and the tail of the brain's
next request says it. A hook fired inside a subagent carries the subagent's mode
and an `agent_id`, and sets nothing. Shift-tab fires no hook, and the transcript writes its
`permission-mode` record only as a prompt is sent, so a mode changed at an idle
prompt is heard at the session's next prompt, and one changed mid-turn at its next
tool call. The
event-specific fields below were read out of the Claude Code bundle. Payloads captured on
2026-09-14 carry no session title, so a session's name is the newest
`custom-title` record in its transcript. Hands sets that name itself: a `UserPromptSubmit`
hook's reply may carry `hookSpecificOutput.sessionTitle`, which Claude Code writes
as a `custom-title` record and shows on the terminal's tab, exactly as `/rename` does.
The latest name wins, whoever set it.

After each turn a session finishes, hands asks the summariser's model whether the
session's name still fits, showing it the name and the turn's closing reply
(`hands.voice.naming`). A new name, three words at most, waits in `Names` for that
session's next prompt. Each judging is one `name.judged` event: the name before, any name decided and not yet given (`pending`), the reply, the
name decided, and what came of it (`judged`: renamed or kept, or, failing the event, unread, failed, or
refused). A hook can set a title only at a start or a prompt, so Claude Code's tab
shows its new name from its next prompt on; hands lists the session by it at once, unless a
`/rename` has set another since it was decided (`Names.current`). Spoken, a session is its project and then its
name, as one identifier: "cc-hands, naming fix".

| Event | Payload fields |
|---|---|
| `SessionStart` | `source`, `agent_type`, `model` |
| `UserPromptSubmit` | `prompt`, `prompt_id` |
| `Stop` | `stop_hook_active`, `last_assistant_message`, `prompt_id` |
| `PermissionRequest` | `tool_name`, `tool_input`, `permission_suggestions` |
| `PostToolUse`, `PostToolUseFailure` | `tool_name`, `tool_input`, `tool_use_id`, and the response or the error |
| `Notification` | `message`, `title`, `notification_type` in `permission_prompt`, `idle_prompt`, `auth_success`, `elicitation_dialog` |
| `SubagentStart` | `agent_id`, `agent_type` |
| `SubagentStop` | `agent_id`, `agent_transcript_path`, `agent_type`, `last_assistant_message` (absent for a report handed back through a tool) |
| `PermissionDenied` | `tool_name`, `tool_input`, `tool_use_id`, `reason` |
| `TaskCompleted` | `task_id`, `task_subject`, and optionally `task_description`, `teammate_name` |
| `ConfigChange` | `source`, and optionally `file_path` |
| `PreCompact` | `trigger`, `custom_instructions` |
| `MessageDisplay` | `turn_id`, `message_id`, `index`, `final`, `delta` |
| `SessionEnd` | the common fields |

No hook fires when the user interrupts a turn with Escape or Ctrl-C: no
`Stop`, no `PostToolUse` for the tool it cut off, and no `idle_prompt` afterwards.
Claude Code writes a user record instead, `[Request interrupted by user]`, or
`[Request interrupted by user for tool use]` when a tool was running, carrying the
`promptId` of the turn it stopped, which is the `prompt_id` that turn's
`UserPromptSubmit` carried. The tail reads that record as the `Interrupted` event.
Claude Code sets the session `idle` before it writes the record (37 ms before),
and that status is what moves the session to its prompt (see Sessions, below); the record
says the turn Claude was answering is over, and is what its telling waits for. An
interrupt that flushes a queued message names that message's id instead, and the turn
goes on under it. Only the prompt names the turn: a background
subagent's hooks keep the `prompt_id` of the turn that started it after that turn is over.

Only Claude Code's status moves a session between running and at its prompt. Hooks and
records say which turn it is and what it did: a turn is `Opened`, `Untold` once Claude
Code's idle ends it, and `Told`. A turn opens from a prompt heard with no turn open, which
baselines it, whether or not the busy that prompt set has been read yet. What is submitted
while a turn runs, a queued message or a task's notification, fires `UserPromptSubmit`
with the running turn's `prompt_id` and leaves the status as it was, so it is in
the turn it names. Claude Code gives a prompt an id of its own only at its prompt, so a
prompt under another id means the open turn is over, even when the `idle` between them
was set and set again inside one status read (93 ms apart): that turn is told,
compared as the new prompt's hook is heard, and the new turn is baselined. Only the
brain's prompt hook holds Claude Code meanwhile; a working session's returns as it
spools, so its new turn can have begun first (promptctl-sessions-iwpa.jzl). Any
other id a record carries while a turn is open is a flush's, taken seconds before Claude
answers under it, and joins the ids the turn goes by. A `Stop` carries
the `prompt_id` of the turn it ends, which is how that turn is found in the tail, and it
ends only an open turn that goes by that id, so a `Stop` applied late never ends the turn
after it. A `Stop` with no turn open tells a turn hands never had open, such as the one a
session was in when it was attached, or the last one stopping again after another Stop
hook blocked its Stop, and ends nothing of a last turn told already. The session runs on
past a `Stop` until Claude Code says it is idle. A turn a background task's notification opens fires
`UserPromptSubmit` with an id of its own, as a typed prompt does.

The reply a `PermissionRequest` hook may give is printed on its stdout as
`{"hookSpecificOutput": {"hookEventName": "PermissionRequest", "decision": ...}}`,
where the decision is `{"behavior": "allow", "updatedInput"?: object}` or
`{"behavior": "deny", "message": string}`; empty output decides nothing (read out of
the Claude Code bundle, and verified live: an allow runs the tool, and the agent reads a
deny's message as the tool's error). Permission
prompts, plan approval, and `AskUserQuestion` all arrive through this one hook, which
is why `Held.on` is a union of three and the answer path is one adapter. A question
is answered by allowing it with its own input and an `answers` object added, each
question's text keying the label chosen or the user's own words, several labels
joined with ", " — the shape Claude Code's own dialog answers with (read out of the
Claude Code bundle, and verified live: the agent went on with the answers given by voice).
A plan is approved as its own dialog approves it: allow with an empty `updatedInput`,
so the plan is read from its file as the user left it, and `updatedPermissions`
holding the mode to leave plan mode for — nothing, which returns the session to the
mode it had before it planned, bypass or auto included, or one `setMode` to
`acceptEdits` or `default` when the user names one. Claude Code ignores an allow
without `updatedInput` for a tool that asks the user something, and shows its dialog
instead. Keep planning is a deny, and the agent reads its message as the feedback
(read out of the Claude Code bundle, and verified live). A plan that
runs comes back through `PostToolUse` without its text, as `PlanApproved`.
An answer that does not fit what was asked — the wrong number of answers, a plain
allow to a question, which would run it unanswered, a plain allow to a plan, or a
plan's feedback sent against a tool's request — sends nothing, and the session still
waits.

The documented nine events are not the real set. There are 33:

```
ConfigChange CwdChanged DirectoryAdded Elicitation ElicitationResult FileChanged
InstructionsLoaded MessageDisplay Notification PermissionDenied PermissionRequest
PostCompact PostModelSwitch PostToolBatch PostToolUse PostToolUseFailure PreCompact
PreModelSwitch PreToolUse SessionEnd SessionStart Setup Stop StopFailure SubagentStart
SubagentStop TaskCompleted TaskCreated TeammateIdle UserPromptExpansion
UserPromptSubmit WorktreeCreate WorktreeRemove
```

The daemon subscribes to the events in the table. `PermissionDenied`, `SubagentStart`, `SubagentStop`,
`TaskCompleted`, `ConfigChange`, and `PreCompact` it only passes on (`hands.core.occurrences`), as does a
`SessionStart` from `/clear`: each is told to the user as `/hands:attention` sets its kind, off until set, and is
otherwise a noted utterance. They run in the background. The subagent hooks match `.+`, because Claude Code's own
internal agents (prompt suggestions, `/btw`) fire them under an empty `agent_type`. Each record heard live is one `hook`
wide event: which hook and session, and the branch it was taken by — a Stop `decided`, `let go` at the hold, or
`released` by shutdown, the name a prompt gave. Each permission request held is one `permission` event, open as long as
hands held it, with the reply it was given (`cancelled` when its hook was killed first). A name taken back before its
prompt is one `name.withdrawn` event. One the daemon refuses is a failed event saying why.

`MessageDisplay` is the only
live source of Claude's text: the transcript writes a text block once, after it
finishes (checked on 2026-09-14), while `MessageDisplay` fires with each batch of
finished lines as the text streams. It is dispatched synchronously for every batch,
even to a hook that declares itself async (`forceSyncExecution` in 2.1.330), so its hook
must be fast: the script appends and returns, about 15 ms. Measured on 2026-09-24, with a
40-line reply, when it was an HTTP hook:

- An interactive session fired 35 to 40 batches, one per finished line or two,
  0.1 to 0.5 s apart. `claude -p` fired one final batch holding the whole text.
- At most one batch is in flight. Against an endpoint that took 1 s to answer, 16
  batches arrived, each carrying every line since the last, and the last one came
  4.8 s after the turn had ended.
- The turn itself took the same time against a fast endpoint, a 1-second one, a
  refused port, and a port that accepts and never answers: 11.3 to 12.6 s every
  time. A daemon that is slow, down, or hung costs narration lines, never the
  agent's speed.

The tail, not a hook, is how
the daemon reads tool calls and their results. `PostToolUse` and `PostToolUseFailure`
are subscribed for one fact the tail would give too late to use: that a tool the
daemon is still waiting on a permission for has run, because its dialog was answered
at the keyboard. They are declared `async`, so the script they run on every tool call
never holds the agent up.

**Installing the hooks.** The repository is a Claude Code marketplace
(`.claude-plugin/marketplace.json`) whose one entry, `hands@cc-hands`, is the directory
`plugin/` of this repository: Claude Code copies it into its plugin cache at install and
at `claude plugin update`, by the commit it was copied at, and runs nothing of hands' to
do either, so no one is asked to accept a command. Its files are `.claude-plugin/plugin.json`,
`hooks/hooks.json`, the hook script `hooks/spool.sh`, and the skills. Every hook, `MessageDisplay`
among them, runs `/bin/sh ${CLAUDE_PLUGIN_ROOT}/hooks/spool.sh` in exec form: the OS's
own `sh`, named by absolute path, so nothing is looked up on `PATH` and nothing hands
installs or runs is needed, and the script's parent is the claude process. The attention
skill runs `hands-attention`, a console script hands installs beside `hands`, whose
shebang is the interpreter hands was installed with. Installing the plugin installs the
hooks; disabling or uninstalling it removes them, and no settings file is edited by hands.
`hooks.json` and the script are generated from `hookconfig` (`python -m
hands.sessions.hookconfig plugin`), and a test fails when either checked-in file differs
from what `hookconfig` renders. The plugin and the installed hands meet at the spool's
format, which the script is rendered from (`hands.sessions.spool`), at `hands-attention`
and `hands restart`, and at the events `hooks.json` subscribes: a plugin older than the
hands misses the hooks added since, until it is updated.

**The spool.** Each hook's script appends one record to `<home>/spool/<session_id>.jsonl`
and returns: the payload verbatim, the claude pid (the script's `$PPID`), and the fritter
address from `FRITTER_SOCKET`, which only the hook's environment has. The home is
`HANDS_HOME`, or `~/.hands`. The script reads the whole payload before it writes, stages the
record beside the file with a newline either side, and copies it in under an exclusive
`lockf` on the file: a session's hooks overlap, as parallel tool calls fire their async
hooks at once, and `sh` and `cat` write 4 KB at a time, so two big
records would interleave without the lock. The kernel lock dies with a killed hook. The
newline before each record ends any line a killed hook left torn, so a torn line is one
bad line, which the reader reports and passes. The script exits 0 with no output on
stderr whatever happens, so no session ever shows a hook notice because of hands' state:
measured on Claude Code 2.1.330, an HTTP hook to a hands that is down shows `ECONNREFUSED`
on every prompt and tool call, one to a hands that hangs stalls the session for its
whole timeout, and `SessionStart` cannot be an HTTP hook at all. A record the script cannot
write at all is the hook's own failure, not a state of hands', and the session is told it
as a `systemMessage` where its user reads what a hook says: as it starts, at each prompt,
and at a permission dialog; never from an async hook, whose output goes to the model. At
`SessionStart` the script prints the turn-end instruction (`hookconfig.OVERVIEW`), gives a tapped session's
commands back what its tap replaced through `CLAUDE_ENV_FILE`, and prunes files in the
spool unwritten for a week (`spool.KEPT_DAYS`), so a machine whose hands never runs keeps
no session's events past a week of its going quiet.

The daemon reads the spool (`hands.sessions.spoolreader`), woken by a kqueue on the
directory: removing a record's staged file after the append is the change that wakes it.
Each session's file is read on from where hands left it (`<session_id>.read`, by inode and
offset), complete lines only, and its records are heard one after another in the order its
hooks ran, while sessions go on beside each other. What the files held as hands started
is past: it is folded into the membership files (`Hearing.past`) before the first sweep,
and never told as news. Everything after is live (`Hearing.live`).

**Membership.** The daemon keeps `~/.hands/sessions/<session_id>.json` from the spooled
records (`hands.sessions.membership.record_hook`), with the hook's pid, `cwd`, and
`transcript_path`; that file is the one record of the session's membership, written by
one writer. Its modification time is the spool file's at the read, so a session read back
after hands was down is judged by when its process last spoke, and a pid since reused is
never taken for it.

A session running before the plugin was installed, or reloaded with `/reload-plugins`,
never fires `SessionStart`. So every other hook writes the file when no membership file
names the hook's claude process, and the daemon takes the session its file names
(`Located`) before it applies the hook: such a session joins on whatever it fires first.
The file's `transcript_path` follows the transcript: Claude Code renames it,
subagents and all, into the worktree's project as the session enters one
(`EnterWorktree`), and every hook after names it there. A hook of the session the process
holds rewrites the path when the file's no longer exists and its own does; PostToolUse
runs in the background, so a hook fired before the rename can land after it, naming the
path the rename left, and writes nothing. Only the transcript follows hooks; a hook's `cwd` is the shell's, which a `cd` moves too,
so the session's `cwd` stays the start's. Keying on the process keeps a late hook from a
session the process has moved on from (a `/clear`, a resume, a `/branch`) from writing a
file that would outrank the new session's: which session a process holds is the sweep's
one rule, the newest file naming it (`hands.sessions.membership.holders`).

The tail never keeps a transcript's path: every read takes it from the registry, and its
read position names the file it is in by device and inode. A renamed transcript is read
on from where it was; another file under the session's id, or one shorter than what was
read, is read again from its start.

**What waits.** Hooks run in the agent's critical path, and `MessageDisplay` and
`SessionStart` dispatch synchronously, so every hook appends and returns. The sole
exception is `PermissionRequest`, where waiting is the feature: its script makes a FIFO,
`<session_id>.<pid>.reply`, opens it read and write before it spools the request, so hands
never finds it without its reader, and waits for one line, hands' answer or an empty line
that leaves the question to the dialog. Claude Code shows the dialog about 2 s after the
hook starts, while it waits, so a hands that never answers costs the user nothing. Its
timeout is declared in the hook config, a day. A name hands decided for a session waits
for its next prompt as `<session_id>.title`, which that prompt's hook takes and prints
(`hands.sessions.names`); a `/rename` set before then takes it back.

**The dialog and the hook race.** Claude Code shows its
permission dialog at once and runs the `PermissionRequest` hook beside it, and
whichever answers first decides. An answer typed at the dialog does not end the hook;
it runs on to its own end and its output is ignored (measured on 2.1.330: it was still
waiting through the turn's end, and got SIGTERM only at `/exit`). So the daemon never learns of a
keyboard answer directly. It learns that the session moved on: the asked-about tool
finishing (`PostToolUse` or `PostToolUseFailure` with the same tool and input, or for a
question the same questions, since it comes back with the answers added), the session
at its prompt, or the next `UserPromptSubmit` or `SessionEnd`, withdraws the waiting
reply: an empty line on the hook's FIFO, which prints nothing. A `UserPromptSubmit` withdraws only the dialogs asked before it reached
the daemon: a dialog is held as its hook arrives, and a prompt's hook is applied after a transcript read, so a
prompt typed before a dialog came up can be applied after it. A `PermissionRequest` asked while a dialog is up does not:
Claude Code queues its dialog beneath the one on screen, so a session holds every dialog
it has stacked, in the order asked (`Session.dialogs`), and each waits for its own answer. A hook killed first spools an
`unheard` record from its TERM trap as it goes, which ends the wait with no reply at all, so a later voice answer hears
that the request is gone rather than that it went through; an answer that finds the FIFO without a reader is lost the
same way. That is how a keyboard refusal arrives: answering No or Esc at the dialog fires no post-tool hook and no
`Stop`, but Claude Code aborts the turn, which kills the waiting hook. A request spooled while hands was down is past:
its dialog has stood alone since. Hooks ask whether a hands hears one at a time, each under the lock on `.asking`, and
hands takes its lock on `.hearing` under that lock too, so a `.hearing` it finds held is another hands', which it
refuses to hear beside. It holds `.asking` on until it has caught up, so no hook asks it before past ends: every hook
still waiting then waits on an earlier hands, one that was down or died holding it, and is let go, and every request
after is heard live. A permission
request from a session the daemon has not heard of joins the session first, so it is
asked aloud like any other.

## Transcripts: the live tail, and backfill

Claude Code appends to a session's JSONL while the turn runs, one record per content
block, each written once when the block finishes. While this design was written, its own session's transcript held a record 21
seconds old in the middle of a turn. So the daemon reads transcripts continuously, not
only when a turn stops.

**The recognisers** run today. `hands.core.steps.recognise` takes one `Call` — a tool
call, the record it was written in, and the result that came back — and gives the `Step`
it is, through one table keyed by tool name `[LAW:one-type-per-behavior]`. A recogniser
claims a call only when the record carries what its step asserts, so failure needs no
case anywhere: a failed edit records no patch, and is therefore an `Other` rather than an
`Edited`. `hands.core.turn.Opening` is `Asked | Notified | Commanded | Shelled`, what opened
the turn; a question Claude put to the user is the `Questioned` step.

**The tail** runs today, in `hands.sessions.tail`. From the moment the registry lists a
session, the one `Reader` (`hands.sessions.reader`) reads its status and then what its JSONL has
gained, ten times a second, and again through now before each of its turn's hooks, a prompt or a Stop, is
applied, so the model decides that hook on what Claude Code had written by then however fast it wrote
it; it hands each new record to the recognisers. A read decides what it read and lets the registry perform it in each
session's own order, so no session's hook waits on another session's repository being compared. A turn the registry heard of by a hook is never
history, however much of it Claude Code wrote before the file was first read. Nothing re-reads the file from its start:
one `Following` per session holds the byte offset, the turn that is open in it, the steps
recognised so far, and how many of them the session has been told. It also keeps up to eight
turns that ended before it, each with every prompt id its records carry, because the narrator
can be seconds behind. A turn that ended is let go of once it is told, or once a later turn
is told. A prompt id that no kept turn carries tells nothing, rather than telling another turn. Measured live on
2026-09-21, a record becomes a step 96 to 305 ms after Claude Code wrote it, median 160 ms
— the poll period plus the read, which is what sets how late a turn narrated *while it
runs* can be. A `Stop` does not wait for that poll: `tell` reads the rest of its own
transcript first, so the turn is told from the whole of what has been written.

`tell` is given the prompt id of the turn that ended and tells that turn, whatever has
been read since `[LAW:no-ambient-temporal-coupling]`: a `Stop` and the next prompt in quick
succession, or an interrupt and the next prompt, would otherwise have the new turn told in the
old one's place. It returns a `Telling`, which carries the turn's number as well as its untold
steps, and marks nothing until the narrator says it was spoken. A summary that fails is never
marked told, and the mark a slow summary makes lands on the turn it was made of, found by its
number, never on one that opened while the model was answering.

What a turn sets out to do is heard while it runs (see "Streaming" below); what it came to is
told at `Stop`.

**Backfill.** When the daemon attaches to a session that has been running for an
hour, `read_session(session)` and `read_turn(session, turn, since)` read the same file
through the same recognisers. What it hands over is `Happening = Opening | Step`: what opened
each turn as well as each step of the answer, because the steps alone say how a session
spent an hour and never what for. A `Turn` keeps the two apart, because it is summarised
as a whole against its request; a reading of a session nobody heard has no whole to
summarise, and hands them over in the one order they make sense in. Both are put into
words by the same `describe`, so a request cannot be worded one way in a turn and another
in a reading `[LAW:one-source-of-truth]`.

The whole file is folded and only then cut at the record named, so a call made before the
cut and answered after it is still one step that knows its result; read from the mark on,
that result would arrive with no call to belong to. A call the session has not come back
from is shown — it is working on something, and that is worth saying — but it is not
marked as read: a mark names a record and a reading goes on from after it, so marking a
call still in flight would spend its result on nobody, and the reader would be told the
suite was being run and never told what failed `[LAW:no-silent-failure]`. Only a call a
reading *ends* on, so that one the session carried on past cannot hold the mark behind it
for ever. The mark is the last record *every* happening of which is settled, because one
record holds a text and the call it introduces, and marking it for the text would go on
from after the whole record and lose the call's result with it. A reading answers two
facts separately — `more` for history it did not reach, `working` for a call that has not
come back — because told as one the brain cannot tell "read on" from "wait and ask
again" `[LAW:types-are-the-program]`. A mark this transcript never held is said rather
than read as a mark at the start, which would tell the whole session over again as though
it were new.

```python
# One variant per kind of thing a turn does. Every step names the record it came from, except
# where there is no record to name: one that carries no uuid, and the closing reply the Stop hook
# hands over before Claude Code has written it.
Step = Said | Edited | Ran | Tested | Looked | Planned | SubagentDispatched | Questioned | Other

@dataclass(frozen=True)
class Said:       ref: Ref | None; text: str                 # assistant text; never spoken as is
@dataclass(frozen=True)
class Edited:     ref: Ref | None; path: str; created: bool; change: str   # Edit, Write, MultiEdit, NotebookEdit
@dataclass(frozen=True)
class Ran:        ref: Ref | None; command: str; purpose: str | None; failed: bool; output: str; git: tuple[GitChange, ...]
@dataclass(frozen=True)
class Tested:     ref: Ref | None; runner: str; passed: int | None; failed: int; failing: tuple[str, ...]
@dataclass(frozen=True)
class Looked:     ref: Ref | None; tool: str; target: str; found: str   # Read, Grep, Glob, web tools
@dataclass(frozen=True)
class Planned:    ref: Ref | None; task: str; change: str    # TaskCreate, TaskUpdate
@dataclass(frozen=True)
class SubagentDispatched: ref: Ref | None; agent: str | None; description: str; report: str | None
@dataclass(frozen=True)
class Questioned: ref: Ref | None; questions: tuple[Question, ...]   # AskUserQuestion
@dataclass(frozen=True)
class Other:      ref: Ref | None; tool: str; input: str; result: str; failed: bool  # named and summarised, never dropped

GitChange = Committed | Pushed | Branched | PullRequested   # what a command did to the repository

@dataclass(frozen=True)
class Asked:      ref: Ref | None; text: str    # the user's own prompt, typed or sent through the SDK
@dataclass(frozen=True)
class Notified:   ref: Ref | None; text: str    # a background task's report, handed over as the next prompt
@dataclass(frozen=True)
class Commanded:  ref: Ref | None; name: str; args: str; output: str | None   # a slash command the user ran
@dataclass(frozen=True)
class Shelled:    ref: Ref | None; command: str; output: str | None           # a `!` command the user ran

Opening = Asked | Notified | Commanded | Shelled   # who opened the turn, so nothing is told as something asked that was not
Happening = Opening | Step          # what a reading of a session is made of; an opening is markable like a step

@dataclass(frozen=True)
class Changed:  path: str; added: int | None; removed: int | None   # None counts for a file git reads as binary
@dataclass(frozen=True)
class Commit:   sha: str; subject: str
@dataclass(frozen=True)
class Delta:    files: tuple[Changed, ...]; commits: tuple[Commit, ...]; patch: str

# Empty says the same thing three ways — nothing changed, no repository, git unreadable — because all three
# are the same silence to a listener, who is told what happened rather than what did not. The log says which.
```

**What the records really say**, read out of 900 transcripts on 2026-09-21, against which
three lines of the design above were wrong:

- `toolUseResult` is *absent* from about one result in five — every error writes a string
  there instead of an object, and so does every result Claude Code's own harness handled,
  such as output too large to inline. The `tool_result` block's content is the only part
  always present, so a recogniser may prefer the structured record and never require it.
- A command that fails is marked by `is_error` on the block, not by the `Error: Exit code N`
  prefix this document used to claim: one result in 15,098 began with `Error:`, while 448
  were `is_error`. A failing test run is `is_error` too, which is why `Ran.failed` is the
  command's exit status and not a reason to stop recognising the run.
- `gitOperation` is a *set* of operations, not one: of 850 sampled, 70 commit and push
  together and 30 open a pull request and push. So there is no `Committed` step — a commit
  is a `Ran` that names what it did to the repository, and one record stays one step.
- This Claude Code has no `TodoWrite` and no `Task` at all (zero calls in the sample); it
  plans with `TaskCreate` and `TaskUpdate` and delegates with `Agent`. An update records the
  task's id and its new status and never its subject again, so `Planned` is one task and
  what happened to it.
- A file written from nothing records an empty hunk list and its text in `content`, because
  there was nothing to diff it against. `Edited.change` is therefore the hunks for an edit
  and the whole file for a create.

`Tested` is a `Ran` whose output a test runner wrote. Each runner is five patterns in one table
— what proves it ran, how it counts what passed and what failed, how it names a failure, and
the lines that say why — fitted to output captured from pytest, vitest, cargo test and go test,
passing and failing, and kept in `tests/fixtures/testruns/`. Every pattern reads output in time
linear in its length: the daemon matches every command's output as it reads a transcript, and
Python's `re` holds the GIL for a whole match, so one pattern that backtracks without bound
stops all of hands. `tests/test_steps.py` holds every runner to that over a million characters
of each shape the patterns repeat over. `go test` counts nothing it did not fail, so
`Tested.passed` is None there and a run's failures are counted by the names it printed. A run
is counted by the summary lines its mark found and by nothing else in the scrollback, added up
across them: a workspace prints one summary per test binary, and vitest counts its files on the
line above the one that counts its tests. A command is a test run because its output is a
runner's, never because of how the command was spelled, so `make test` and a script reach the
same table — and `Tested` is claimed only where those counts are the whole story. A command
that failed while nothing is counted failing did more than run a suite, and so did one that
committed on its way; both stay the `Ran` that carries the output saying what else happened.
`go test` writes its package line the same way for a package that never built, with the reason
where the time goes, so a package line counts only when it carries the time it took. Questions
asked in plain text rather than through `AskUserQuestion` are not a step: they are read off the
turn's closing text when it is narrated.

Record shapes worth knowing, observed in transcripts on 2026-09-14:

- `ai-title` → `aiTitle`. Claude Code's own title, often twenty-five words long, and shown
  nowhere the user looks. Hands never speaks it.
- `custom-title` → `customTitle`. The session's name, set by `/rename` or by a hook's
  `sessionTitle`. Use it for `list_sessions` labels.
- `assistant` → `.message.content[]`, blocks typed `text` | `thinking` | `tool_use`.
  `text` and `tool_use` are both content. A Bash `tool_use` carries a `description` of
  its purpose.
- `user` → `.message.content` is a plain string for real user turns, or an array of
  `tool_result`; `isMeta: true` marks injected reminders. The record's top-level
  `toolUseResult` holds the structured result: `structuredPatch` for edits and writes;
  `stdout`, `stderr`, and `interrupted` for commands; `gitOperation` for a commit, a
  push, a branch change, or a pull request. It describes one call, so it says which call it
  belongs to only where the record carries a single result.
- `permission-mode` → the session mode, written only as a prompt is sent; the hooks report it sooner.
- Every record: `uuid`, `parentUuid`, `timestamp`, `cwd`, `gitBranch`, `sessionId`.

**Prose is the smallest part of a turn.** In one session sampled for this design there
were 24 assistant text blocks and 157 tool calls; the text came to 126 thousand
characters and the tool results to nearly 2 million, most of them screenshots. Happy
narrated only the text, which is the least of what happened (failure mode 2). Here the
recognisers cover the rest, and the length budget applies to what is spoken, after
summarising.

**Subagents.** On the parent's transcript a subagent is one call and its report, which
becomes `SubagentDispatched`: an `Agent` call, or a `Skill` call whose result says `forked`, as
/code-review's does. Either result carries the subagent's `agentId`. Its own records are
in `<session>/subagents/agent-<id>.jsonl`, every one with `isSidechain` true; the
parent's transcript holds none of them. Where the subagent reports back, in a task
notification whose `<task-id>` is its `agentId` and whose `<summary>` reads `Agent
"<job>" ...`, or in the result of a call that ran it in the foreground, its transcript is
folded by the backfill's own fold and told as a part of that turn of its own, named by the
job the parent gave it, "the subagent's work on <job>" (failure mode 21). The record the transcript
starts from is that job, not work: a subagent's prompt, or for a fork, the parent's
launching call copied in. A notification whose summary names no agent is a background
command or a monitor. The notification is read with the telling that answers it, never
again with a later telling of the same turn.

**Results outside the transcript.** A formatter, a code generator, or a `sed` in a
shell command changes files that no `Edited` step names. So at `UserPromptSubmit` the
reducer emits `Snapshot`, and the reader records the target's `HEAD` and a tree of
everything git would keep; at `Stop` it emits `Compare`, which diffs that tree against
one taken now, and lists the commits reachable from where the turn ended and not from
where it began. A turn told a second time is read from where its first reading left off
instead (see "What git says is not the model's to say"). The summariser gets the `Delta` beside the steps, because it is the
result of all of them together and the file a `sed` changed belongs to no step at all.

A baseline is taken only from a session sitting at the prompt, because a turn opens there
and nowhere else. Claude Code sends the hook for a prompt queued while a turn runs, and
a `Stop` the daemon never heard leaves a session working as far as the registry knows;
baselined again at either, a turn would be compared against the middle of its own work and
everything it changed before that second prompt would be missing from the one telling
that names it `[LAW:no-ambient-temporal-coupling]`. A baseline whose `HEAD` could not be
read is no baseline at all. `rev-parse` says nothing both for a repository with no commit
yet and for one it could not answer for, and silence has more causes than a clock can
account for — a `HEAD` caught mid-rewrite by a checkout in the next terminal along, a
ref that cannot be read, a deadline with nothing left on it. So unbornness is asked for
rather than inferred: `symbolic-ref` answering means `HEAD` names a branch that no
commit is on, which is what every repository looks like between `git init` and its first
commit, and nothing else counts. Read as unborn, a baseline that is really unreadable
compares against no commit, so every commit ever made in that repository is reachable
from where the turn ended and not from where it began — and the turn is spoken as having
made all of them `[LAW:parse-dont-validate]`.

The tree is written through an index of the daemon's own — the repository's index
copied to a scratch file, `git add -A`, `git write-tree` — so nothing is staged,
stashed, or reverted, and the repository's own index is never written. `git stash
create` would do most of this and is what this design first said, but a stash holds no
untracked file, and the file a code generator just wrote is exactly what a turn must be
able to name; it also touches the repository's index to do its work. The index is
copied rather than started from nothing because it carries what git already knows about
every file: 0.105 s against 1.409 s on a repository of 20,000 files, and this is taken
as a prompt is heard, while its turn may already be at work `[LAW:carrying-cost]`. The one baseline left behind is one
unreferenced object per content git has not stored already, which its own housekeeping
collects. Content is what git names an object by, so a file that does not change costs
its size once however many turns read it: measured at 1.6 MB the first time two hundred
untracked files were seen, and nothing at all on the two readings after.

`Compare` is its own effect, emitted before `Summarise` and performed before it, rather
than read when the summary is made: summaries are made one at a time and take seconds,
and by then the session may have begun another turn, whose changes would be told as
part of the one before it `[LAW:no-ambient-temporal-coupling]`. It starts the reading
and waits for none of it. The effect queued after `Compare` is the one that has the turn
spoken at all, so a reading
that is slow, that fails, or whose handler is cancelled must cost the turn its delta
and never its telling `[LAW:no-silent-failure]`. Measured: the stop hook waits 0 ms,
and the prompt hook 40 ms here and 145 ms on 20,000 files, against a baseline's whole
budget of `delta.BASELINING`. A baseline and a reading are both best effort and
neither may cost the turn what it was read for, so both are performed under one guard
rather than one guard each `[LAW:single-enforcer]`: a baseline may not fail the prompt hook
waiting on it, and a reading may not cost the turn the `Summarise` queued behind it.

A baseline is held from the moment its snapshot starts, so a reading that needs one still
being taken waits for it; where it could not be taken at all, the turn is told without a
delta. Readings stay one per telling, in the order the tellings are made.

Everything the summariser is shown of a delta is bounded by the `Budget`, commits
included: a turn that pulls or rebases brings them by the hundred, and the count is the
story where the subjects are not. The reader keeps no more than `MOST_COMMITS` of them
for the same reason it keeps no more than `MOST` characters of patch — and asks for no
patch at all past `MOST_LINES`, because git hands back a whole diff before a character
of it is cut, and a turn that generated a million-line file inside the repository would
otherwise have all of it in the daemon at once. The numstat counts that decide this cost
one line a file and are already in hand, and what is left when the patch is refused —
the files and their counts — is all of a diff that size that would have survived the
budget anyway. A numstat that could not be read is not a numstat reading nothing: read
as the second every count is zero, and the bound is not a bound at all on the one diff
whose size was the reason to ask `[LAW:no-silent-failure]`.

A reading is held for every turn that stopped, and past `HELD` of them the *newest* is
the one dropped. Readings are bounded and the `Summarise` effects they pair with are
not, so the two stay in step by position alone; dropping the oldest would hand every
telling after it the delta of the turn after its own, which is the one thing this
pairing exists to prevent. Dropped from the back, the turns past the bound are told by
their steps and every turn handed a delta is handed its own.

Within a reading the commits are read before the tree, because they are two fast
commands where `git add -A` is the slow one: a turn whose commit is the one thing worth
saying about it should not lose that because the tree ran past the reading's deadline.

One reading is made for every turn that stops, held in the order the turns stopped, and
every telling takes exactly one — including a telling whose summary failed. That is the
whole of what keeps readings and tellings in step. Held back for a turn that could not
be summarised, a reading would be taken by the next turn's telling, and a listener can
do something about changes they did not hear and nothing about changes attributed to
the wrong turn. The snapshot races the agent's first edit by however long the model
takes to start, which is seconds, and an edit that wins the race is still an `Edited`
step.

## Summaries: spoken form, and the summary tree

Nothing is read verbatim. Claude writes for a screen, and markdown, code, tables, paths,
and hashes cannot be heard as written, so every word that reaches the speaker is
summarised or transformed first.

**What runs today** is the top level of the tree: each finished turn is handed to the
brain with what git says the turn did and the turn's question where it ended on
one, as described below. The sections are opened when the user asks for more (`expand`, below). When a live session's `Stop` arrives, the reducer emits
`Summarise(session, closing)`, and `narrate` in `hands.voice.narrator` asks the tail what
that session has not been told. A turn opens at the last user record that is
not `isMeta`, not `isCompactSummary`, whose content is a string or a block list with no
tool result in it, and that does not follow a tool call or tool result: a message sent
while a tool runs belongs to the turn under way, and an image or document attached to a
prompt is named rather than read. The opening is `Commanded` for a record that opens with
Claude Code's slash-command markup (`<command-name>` or `<command-message>`), `Shelled` for
`<bash-input>`, `Notified` when its `origin.kind` is `task-notification`, and `Asked`
otherwise. What a command printed (`<local-command-stdout>`, `<bash-stdout>`, and their
stderr, marked) is a record of its own after the command's; it opens nothing, and joins the opening
whose record it names as its `parentUuid`, with terminal escapes dropped (`hands.core.turn.printed`). A
command and its output are as often written as a `system` record of subtype `local_command` as a user one,
and are read the same either way; such a record carries no prompt id and is no answer of Claude's. A command
written as the words typed — `/compact` ahead of its compaction, a skill run in a fork of its own — is `Commanded`:
a slash and a name, in a record with no `promptSource`, which Claude Code writes on every prompt it sends Claude, one
that opens with a slash included. The record `/compact` writes once it has run, under the same prompt id, is that
same command (`hands.core.turn.recorded`), not a second turn. The steps are assistant text (`Said`) and tool
calls matched to their results by id, each handed to `recognise`; thinking blocks are
skipped, because thinking is how Claude reached a result rather than a result. A
subagent's records are in its own file, and are folded only from there.

**A turn can stop twice.** Another hook may block a `Stop`, and the same turn then runs
on to a later one. So the tail keeps, per session, how many of the open turn's steps were
told and a closing reply told before its record existed, and each telling holds only the
steps beyond them, which is why the first half of a long turn is not heard twice. A turn
that opens forgets both, and a session the registry stops listing is forgotten whole.
Verified live on 2026-09-21 with a second `Stop` hook that blocks once: the first stop was
heard as what the turn had done, and the second as `echo second` and nothing before it,
1.41 s and 1.21 s from `Stop` to the spoken summary.

The steps are only half of what a second telling has to get right. The opening belongs to
the whole turn, so it goes in front of the summariser again — and a small model handed a
request twice answers it twice, which is what was heard on 2026-09-21: a second summary
restating the first half, out of an opening naming all three of the original actions, over
steps that held none of them. So which telling this is, is carried in the turn rather than
inferred beside it. `Turn.standing` is `Answering` or `Continuing(told)`, `render` matches
on it, and a continuing telling is shown its opening framed as context, with how many steps
have already gone out and an instruction to report only what follows
`[LAW:types-are-the-program]`. A flag beside the turn would have done the same job and left
the two readings of one opening uncounted by the type checker; an eval case is the same
real turn told both ways.

The stand-in reply is kept because the hook and the transcript disagree for a moment:
measured over twelve live turns, the reply `Stop` carries is never yet in the
transcript when the hook fires, and its record lands 46 to 77 ms later. So the hook's
copy stands in as the turn's last step while the record is missing, and gives way to
the record — never telling the reply twice — because Claude Code only appends, which
puts that record first among the steps not yet told `[LAW:one-source-of-truth]`. What
is *not* covered: a tool result written after a turn was told is never told, because its
call was already told as having none. Every call was paired with its result at `Stop`
in all twelve turns, so this is out of reach at a `Stop`. Progress does not reach it either:
it says what a call sets out to do, never what came back.

The narrator hands a finished turn to the brain as a turn of its own, and the
brain says it in its own words, so what the user heard is in its history and it can
answer about it. A summariser beside it, asked with `/btw`, left the brain's history
without it: on 2026-09-30 hands told the user a session asked about PR 68 and 69, and asked
what those were, the brain said no session showed them. What is handed is the last thing
the turn said — the session's own account, whose author knows what PR 68 is — bounded at
`REPLY_SHOWN` characters, since every turn told grows the brain's history toward
compaction; then what hands read of the turn that those words may not say, from the
summary tree; then the question it is waiting on, which the brain is told to end
on. If the brain cannot take the turn, hands says as written that it could not tell it,
and nothing more. Each working session is told at `SessionStart`, by the plugin's hook script, to end every
turn with a concise, speakable overview. A turn the user stopped before it did anything is handed
on like any other, its record adding that the user interrupted it. Each summary, and how it was
delivered, are facts on the turn's utterance.
A transcript that cannot be read is said as "cc-hands finished a turn, and I could not
read it." without the model and out of the replies the audit log records, and logged as an error, a `Logged` line.

For the brain, a narration waits in a queue of `BrainStage`'s own, and the user's turn goes ahead of it: a narration that waited while the brain
was answering is asked only once no words of the user's are waiting. What the narrator
says as written waits in the same queue (`Aloud`), so a session's end is heard after its
last turn. Each turn is one `voice.turn` wide event, and its `queued_ms` is how long it waited in its queue.
Its `waited_ms` is how long the user waited from the end of their clip to the turn's first word on the wire,
`transcribed_ms` and `queued_ms` are where that wait went before the brain was written to; words that waited behind a
turn together are timed from the last of them. Each call the brain's replies made (`tool.call`) is a child event under
it, timed as the stage heard it on the wire. Each model round trip is the proxy's own `Exchanged` line, which carries a
span inside the turn's (`span`), and reaches the collector as a `proxy.exchange` span under it: no second record of a
round trip is kept. The brain's other requests in a turn, a subagent's or a fork's, and one hands held, are the turn's
too, a side question hands forks from the brain's newest main turn among them. The router decides each exchange's span as it routes it,
and an exchange made for no unit of work, a wrapped session's through the tap or the brain's outside a turn, is a
`proxy.exchange` span at the root of a trace of its own, saying its session, kind and path. A turn hands stopped mid-way
still emits its event, cancelled, with what it had done.
The event also says what was typed into the brain (`asked`), whether the user barged in on the turn (`interrupted`), how
many times they interrupted it and stopped nothing of it (`barge_ins`, counted with `round_trips`, `tools` and `refused`), and
how many barge-ins its own note tells of and how long it waited on the speaker to say what they cut off (`barge_ins_told`, `told_ms`).
What the user did not hear of a turn they spoke over is told in the next turn's note, after their words, so it is in that
turn's `asked`. A barge-in presses nothing and holds no request: the turn runs to its own end, said to nobody.
The note quotes the last sentence the speaker played to its end, then the rest of the reading it was cut off in
(`Player.next_barge_in`), the turn's words past the last of them the speaker played, a sentence still on its way to the speaker
included, and its calls' readbacks. A turn spoken over that then fails adds only that it failed; a reply broken after the
cut was heard by nobody.

A cut is a barge-in only while something the brain said or asked is still to be heard: a text block still streaming,
or a text block's end or a permission question whose Marker the speaker has not yet played. Each text block ends the
reply as it closes, so its last sentence is said then, before the call after it runs, and a Marker behind it is exact.
Only the text block's own stop, or the start of a block that is neither text nor thinking, ends it: a retry that opens
with thinking goes on with the block the broken reply left streaming, still one sentence. A text block still open when
the turn ends, in a reply broken past its retry or a brain that failed, ends with the turn, and hands' lines waiting
behind it are said. Words said while the brain works in silence stop nothing: they are the next turn, and hands answers
them at once in the turn's voice with a line from `ANSWERS` ("Got it. I'll come to that when this is done.", ...), said
after the text block streaming when they arrive, if one is. A turn hands narrates is not answered in, as it is not
acknowledged: what it says is the session's, and an answer said inside it would be read by the utterance tracking as
the telling's own audio. The cut takes the floor from hands with the `UserStartedSpeakingFrame` only it broadcasts,
just ahead of its interruption, and the stage gives it back as the user's turn stops, which Pipecat's
`UserStoppedSpeakingFrame` says of every turn, words or none. Pipecat pairs the two, so no interruption of any other
kind holds the floor. Nothing of the brain's turn is handed on while the user speaks: its text, its permission
questions and the readbacks after it wait for them to stop, then play, as what hands tells of the sessions waits at the
floor, never said over them. What the user's words answer is read once, at the interruption they open with, so a
permission question asked after it is not what they answer.

A user's turn whose tool work is still running `ACKNOWLEDGE_SECONDS` (2 s) after its first call is acknowledged, however
many calls the work takes, unless the user has already heard something of the turn: a word, a permission question,
or their own cut into it, barge-in or not, whose words are answered instead. hands says a short line of its own ("One moment.", "On it.", ...), taken in turn from `ACKNOWLEDGEMENTS` so two turns in
a row are not acknowledged alike. It goes out on the turn's speaker as a sentence of its own, the way a permission
question does, and is kept out of the replies the audit log records, since the brain never said it. A call that comes straight back, a turn
that says what it will do before it calls, and a turn hands narrates are never acknowledged. The turn's event says
each line hands said in it, the acknowledgement and its answers alike (`asides`), with how long after the user's wait
for it began it was handed to the speaker, as the turn's own words are told: a line the user spoke over before it came
to be said is not told. A cut over one of these lines is not a barge-in, since none is the brain's.

The brain's own process is six kinds of event. Its launch (`brain.launch`) runs from the spawn until its input is
up, on which account, model, and config directory, under which fritter (the one hands' package carries), on which
claude (`claude`: hands' copy of the release `hands.brain.pinned` names, refused when it is missing or does not hash to
the checksum beside that version, in words naming `hands install-brain`, whose event is `brain.install`), and in which
conversation (`conversation`: `resumed`, or `fresh` with the one held before it that Claude Code has no transcript of, `untranscribed`), and, where it failed, the conversation it let go of (`let_go`), or
with what failed it: a hands built without its fritter is refused in the words `hands install-fritter` refuses it with. Its run
(`brain.run`), a part of the launch, runs from then until its process ends, with how it ended (`ending`: `exited`, with
its `exit_code`, or `signalled`, with the `signal` that ended it, as fritter writes how its Claude Code ended
(`--ended`), apart from the status fritter exits with, which says a signal as a code a program can exit with too;
`fritter_ended`, fritter having written nothing of its Claude Code, with its own `fritter_exit_code` or
`fritter_signal`; `stopped` by hands' stop, and `hung_up`, its pane closed under it by something other than hands, each
with how what the pane ran ended then, in those same names; `killed` by hands, having outlived its stop; `no_status`,
its pane gone with no status from its process; `never_ran`; `unreadable`, with what its pane's process wrote in its
`status` or fritter in its `ended`, or why that file could not be read (`status_unread`, `ended_unread`), which fails the
run; or `unkilled`, a pane that outlived its stop and that hands could not kill, let go of, with why (`unkilled`)), and the end
of what its pane and its fritter wrote to their stderr (`err`, or `err_unread`), never its screen. A launch that
fails before its run says how its pane ended in the same facts. Each turn typed into it (`brain.turn`), a part of the `voice.turn` that asked it, runs from its typing to its
end, with how long it waited for an empty prompt and how many looks at the screen that took (`at_prompt_after`,
`looks`), how many rows of words it emptied from the input first (`emptied`), the prompt id Claude Code took it under (`taken`), whether that id was of a turn Claude Code already had, so
it queued the words behind or into that turn (`queued`), the id it was told under (`told`), the tools its latest request
offered the model (`offered`), the ids of the turn of Claude Code's that answered it (`ids`), how its telling was found
to be that turn's (`matched`: `id`, or `behind` for words run as the turn behind the one told), and why the order of
the brain's turns was lost while it was in flight (`order_lost`), or with the error that failed it; a turn untaken says
what the take's last look found (`untaken`: `words`, `empty`, `changing`; `no_input`, `bash_mode` or `keys_held`, why its prompt took no keys; `unread` where the screen could
not be read, or `unlooked` where no look had finished) and whether it was pasted first (`pasted`), never the screen. Each clear (`brain.clear`), the Escape and then the Ctrl-C hands presses to stop what Claude Code runs and empty its input, runs from the stop until its Ctrl-C has gone, with whether it was for a turn (`for_turn`), how long it waited before reading whether Claude Code held anything still, to keep its Ctrl-C clear of Claude Code's exit (`spaced`), and how long from the Escape until it read Claude Code holding nothing (`stopped_in`, never less than `spaced`), or with the error that failed it. Its Ctrl-C goes whether or not Claude Code stopped: one that did not is pressed once the stop's time has passed. What Claude Code's turns are is the model's to read: its session is a session of the
one model of a turn (`core/reducer.py`), in a `Sessions` of its own (`brain.process.model`), fed as a working session's
is: its hooks, each applied by the same `Reader.hooked` as a working session's, answered once it is applied, and its
Stop held as a working session's is, and its status and transcript by the same `Reader`, on its period and through now
before each turn hook; each event that model applies is an
`applied`, as a working session's is. What the API failed a turn with is the telling's (`Summarise.failure`), as its
closing reply is. A turn is taken when the model says Claude Code took the text it typed at a `UserPromptSubmit`
(`Submitted`, which says the id it was filed under and whether that id was a turn's it already had), the text as Claude
Code keeps it: out of the tags a long paste comes in, trailing whitespace trimmed. That is handed over in the model's
order, with its tellings, so a turn decided before the words were taken is never their answer.

Which of Claude Code's turns runs, and which telling ends each, has one owner, `ClaudeTurns`, which the brain and its
stage both read. Every words a prompt hook takes that are not filed under a turn Claude Code already had open a turn of
its own: hands' typed words, or a kind `OPENERS` knows (`notified`, a background task's result), or any other. The hook
holds Claude Code until hands has applied it, so a turn's id is known before its first request leaves, and the stage
opens its own turn for it from `Brain.current()`: the user's turn where hands' words opened it, else a turn nobody waits
on, spoken unless do not disturb is on, which keeps what it withheld on its event. A telling ends the open turn it shares an id
with, by the ids it carries (`Summarise.ids`, the told turn's every id as it was decided), however it was told: under a
flushed id, or naming none. Words still waiting in Claude Code's queue at a telling, hands' or a task's result, run as
the turn behind it, which no hook opens; it is named by the first telling no open turn shares an id with. hands' words
filed into a turn Claude Code opened itself are answered by it, and the user's `voice.turn` says which (`joined`); the
stage follows them to whichever turn `Brain.answering()` says answers them. Each turn's reply starts with its first word,
so a turn typed behind one Claude Code opened itself never speaks over it. The work shown is the turn stopped
(`Brain.interrupt`), a turn Claude Code opened itself included. Each `voice.turn` says whether
anyone waited on it (`origin`), what opened it (`opener`), and how its end was matched (`matched`). A turn is typed at once,
even while a turn Claude Code opened itself runs: Claude Code queues the words behind it, and they run in it or as the
turn behind it, so the typed turn's take is bounded from its typing. hands' words filed into a turn nobody waited on
are spoken under do not disturb (`ClaudeTurn.awaited`), and so is that turn's failure; otherwise do not disturb holds both. A
stop that clears Claude Code's queue ends every turn of `ClaudeTurns` still open as `Unran`, since no telling will. A typed
turn rides the turn of `ClaudeTurns` that answers it (`Brain._ride`), and whatever ends that one ends the typed turn with it; stopping a turn
Claude Code opened itself stops the typed turn queued in it. A telling of a turn already over ends nothing, and the turn
behind runs only once the turn ahead of it ends. Before a turn is typed, every dialog the brain holds is refused, and the
turn waits, within its take, for each dialog's hook to be answered, so no key answers one. This order rests on Claude Code waiting on the
brain's hooks, so the brain bounds its prompt hook and its Stop's hold by `TAKE_SECONDS`, and declares each hook's
timeout past that bound (`hookconfig.BRAIN_HOOKS`). The hold ends the moment the Stop is decided: only a Stop still
undecided waits it out, and letting it go sooner would fail every open turn rather than answer any. A prompt hook or Stop answered past `TAKE_SECONDS`, a Stop let go undecided, or
either hook unparsed, loses the order: every open turn fails `OrderLost`, and none is guessed. Anything the model holds untold, or waiting in
Claude Code's queue, when a turn is to be typed is no turn's, for an ask that already failed or one nobody made, so the
turn stops it with Escape and Ctrl-C before it is typed, once, decided on the model as its period and hooks have read it. A turn whose asker stopped waiting is still heard to its end. One that is stopped ends once Claude Code holds nothing
of it, the turn its Escape stopped told or the words it put back in the input taken out of the queue; one Claude Code still
holds `INTERRUPT_SECONDS` after its Escape fails, `StopUnrecorded`, saying what the model holds and what Claude Code showed. The
brain's dialogs are the model's too: each hook is handled as it arrives, and a `PermissionRequest` is held in the model
(`Reader.asked`) before anything is awaited, so what the model holds is every dialog Claude Code has up. A stop, a broken
turn or the brain's exit is an `Ending`: every dialog held is refused with `interrupt: true`, which ends the turn whether
it reaches Claude Code before the Escape or after it, and so is every one asked until a prompt starts new work, never put
to the user. One Claude Code went on past unanswered is refused as let go. Each dialog
it posts to hands' listener is one event: a `brain.permission`, with the tool, the decision, and how long it was held,
and a `brain.elicitation`, which is always declined. A dialog posted for the turn in flight is a part of that `brain.turn`; any other is a part of the
launch. A body hands cannot read is answered as its hook asks, and its event fails saying so. Whatever else fails in
the brain's own work, a turn's typing, a dialog, a hook heard, is said once on the terminal with its traceback. The turn
it was done for, if any, is stopped as an Escape stops it and ends with that error; a permission it broke is refused, and
a hook is answered however its hearing ended, so one whose hearing broke is no turn's and the hooks after it are still heard.
Each side question (`brain.aside`), a /btw forked from the brain's newest main turn and sent through the proxy, is one
event from when it is asked: what it is for (`kind`), the question and its answer, the main turn it forked (`forked`),
which message of the body it sends carries its cache marker (`marked`), or why none does (`unmarked`): the brain's turn
marked none of its messages (`turn_unmarked`) or no message before the question's own can carry one (`no_fork_point`),
its reply's `status`, `request_id` and token counts, how long it waited behind the ones before it (`queued_ms`, absent
for a question that never had its turn; the rest of its duration is its request answered), or why it has none
(`unanswered`): no main turn to fork yet, a main turn hands cannot read to fork from, a refused request, a wordless reply, or its asker's time running out (a
`Deadline` from asking, or for the line an old result goes as a `TimeLimit` from its turn). An explanation is a part of
the `utterance` it delays, a summary of the `summary.backlog` or `summary.turns` pass that asked it, and a name of
its `name.judged`; a line, asked once its result's turn has ended, begins a trace of its own.

**What is in front.** Built: as the user's words reach the brain's stage, hands reads once
what is in front on the Mac's screen (`sessions/front.py`, decided by the pure
`core/front.py`), and the brain reads it after the user's words: the app in front and the
session its front tab shows, or that it shows none. It is never watched between turns, and
a narration is not read against it. The app in front is the one LaunchServices says is
(`lsappinfo front`), whether or not a window of its is on screen; an app that says by AppleScript which terminal its front tab shows
(iTerm2, Terminal) is asked, and any other shows every terminal under it, which names the
session when it holds one. A tab running tmux shows the pane its client is on. A session is
in front when that terminal is on its line of ancestors: its fritter's, its tab's or its
pane's. A screen hands cannot read (no app in front, a refused or unanswered AppleScript,
several sessions under the terminals it shows) is left out of the turn, and the `voice.turn` event's `asker` fact, a
`UserAsked`, records what was read or why it was not, and how long the read took.

**Screen or audio-only.** Built: the user's turn also tells the brain whether they can see a
screen (`core/place.py`'s `Modality`), read as their words reach the stage and recorded on
`UserAsked`. `FloorControl` owns it with the place: a move to the desk makes it `screen`, a
move to the phone `audio-only`, and the brain's `set_modality` tool switches it until the
next move. It is a hint the brain chooses by, never a limit on what hands does.

The rest of this section is planned: step summaries built as steps arrive, and streaming.

**Spoken form.** Built: `core/spoken.py` is a pure function from text to speakable
text, installed as the TTS service's one text filter `[LAW:single-enforcer]`. Pipecat
applies a TTS service's filters to the text of a `TTSSpeakFrame` and to each aggregated
sentence of a model's streamed reply alike, so summaries, announcements, system speech
and the brain's own words all meet there, and text that has not been through it
cannot reach the speaker at all. That last part is why the filter goes here rather than
at each place a frame is built: there are five of those and the brain's own reply
is not one of them, so four enforcers would still have left the largest source unpoliced.
Asking a model for spoken form does not settle it either — that is a rule held as an
instruction, obeyed or not, checked by nobody, and it had already been heard saying a
bare file name while session titles never passed through it at all.

Headings become section cues and lists become counted sequences. Identifiers are split
into words, so `authMiddleware` is "auth middleware". A path becomes its file name, with
its directory only when two files in the same breath share it. Flags become their names,
and hashes, ids, and URLs are named by what they point at or dropped. Code blocks,
diffs, and tables never reach it as text, because they are summarised first; one that
leaks through is replaced by its kind and length, and the leak is logged.

Two things the rules are shaped by. Each asks for a tell that ordinary English does not
have — a diff must announce itself with `@@` or `diff --git`, a table must be two rows
rather than one line with a pipe in it, a hash must carry a digit and a hex letter both,
a path must start at the root or end in an extension on a closed list, and an id must be
mixed case as well as long — because a rule that mangles a sentence costs more than the
code name it fixes `[LAW:carrying-cost]`. A rule with no tell does not merely fail to
help: it takes a word out of the middle of a sentence and leaves it grammatical, so
nothing downstream can notice. "and/or" was heard as "or", "24/7" as "7", a file of
1048576 bytes as "a commit bytes", and `base64_encode` as "an id". That is why the tells
are held by a table of ordinary sentences in `tests/test_spoken.py` that must come back
unchanged, rather than by this paragraph: a promise in prose is a map nobody redraws.

And the last step drops every mark left over, unconditionally — including a line with
nothing in it but marks, which is how a rule across the page and the dashes under a
heading are drawn — which is what makes "no backtick, no pipe table, no fence reaches
the speaker" a property of the function rather than a hope about the rules above it
`[LAW:parse-dont-validate]`. A fence is parsed rather than recognised by its first three
characters: its closing run must be its own character and at least as long, because a
four-backtick block is how a model quotes a three-backtick one, and a length-blind
closer ended the outer block at the inner opening and read the quoted code out loud.

On the streaming path the filter sees a reply a piece at a time, so a list the brain streams
is seen an item at a time and is not counted aloud as a sequence, where the same list inside a summary
is. A fenced block cannot survive that split — its continuation arrives carrying no fence and would be
read out as the ordinary text it resembles — so the reply is never split inside one. Pipecat's
`LLMTextProcessor` stands between the model and the TTS service with `FenceAggregator`
(`voice/spoken.py`), which breaks the stream into sentences and holds a block whole from its opening
fence to its close, reading where one is open by the same rules `spoken` uses. Pipecat flushes that
aggregator when a reply ends and resets it on a barge-in, so a reply that ends inside a fence is said as
its block and leaves nothing behind for the next one. Carrying the open fence in the filter instead was
tried and reverted: Pipecat never tells a text filter that a reply ended, and a reply that ended inside
a fence left every later utterance replaced by a block announcement.

The filtered text is also the reply the audit log records, because Pipecat's assistant aggregator
builds the reply it ends out of what a filter returned: what the user heard, never what was sent to
the speaker. A draft readback crosses the
same seam and does not want a summary's liberties — it is read out so the user can check what will be
sent — which is tracked separately rather than solved by giving the function a mode.

The function is pure and stdlib-only because it is the domain — what a developer who is
not looking can hear — and it therefore cannot log. A leak is returned rather than
logged, and the voice edge logs it, because logging is an effect and `core` is not the
edge `[LAW:effects-at-boundaries]`. The filter is stateless, so a barge-in mid-sentence
leaves nothing to reset.

**The summary tree.** `core/summarytree.py` cuts a finished turn into segments: whether
the user stopped it, what the repository did, the question it is waiting on, what the user already
answered, and one section per topic — the change, the tests, the commit, the commands, what it read, the plan, the subagents,
the other tools, what it said. The topics are not a table of rules written beside the
steps; they are a match over the `Step` union, which already draws exactly those lines, so
a new kind of step is a compile error here rather than a result with nowhere to go
`[LAW:types-are-the-program]`. Every step lands in a section, which is what makes "more on
that" able to reach anything the turn did. A segment holds the happenings it was cut from,
so `opened` renders them through the same `body` the whole turn goes through, and its
`refs` are read off those happenings rather than stored beside them — the record ids a
segment names are the records it holds, and the two cannot come apart
`[LAW:one-source-of-truth]`.

**More on that.** Each telling of a turn is held in `Recounts` with the tree's parts beside the
words the brain was handed, and the handed words carry the session's id, so `expand(session,
part?)` needs no listing first. Asked with no part, it gives each part's line, "The tests: one test
run.", however often it is asked: every part told deeper at once is more than one tool result can
carry. Asked for one part, it opens a rung down a ladder of budgets (`hands.core.drilldown`), each
rung `opened` at a longer one, and the depth is how many times that part was asked for, counted in
the daemon rather than remembered by the model. A Stop that finds nothing new keeps the depth; a
new telling of the turn starts it over. Whether there is more
is measured, by whether the next rung tells any part differently, so a part told whole at a short
rung says so. The deepest rung is still a rendering cut to its budget, for the brain to put
in its own words: there is no verbatim rung, so asking for more never gets code or output read out.
A test run keeps the lines its runner says why in (`Runner.why`: pytest's `E` lines, a Go test's
`file.go:N:` lines, a Rust panic and its message, a vitest `FAIL` and its error), so "the tests"
opens into what failed and why; pytest's own summary line is no use for this, since outside a
terminal it cuts the reason to `- Asser...`.

None of the tree is prose from a model. It is arithmetic over typed steps, and that is the
point rather than an economy: a summariser was measured on 2026-09-21 reporting "version
two point seven point one" for a runner that printed 8.4.1, and a count that is computed
cannot be invented.

**What git says is not the model's to say.** Whether a turn committed is recorded twice —
by the step, when Claude Code writes a `gitOperation`, and by the delta read against where
the turn began — and each sees what the other misses: a `git commit` inside a heredoc
carries no operation for a step to hold, and the delta names it anyway. So the narration
says it, from whichever saw it, in words that carry no hash: "It committed and left five
files different." Asked for this instead, a summariser was measured both dropping the commit
entirely and reading its hash out loud, in the same afternoon. It is handed to the
brain beside the reply, which may say the same, and that redundancy is kept on
purpose — dropping git's clause whenever the reply claims a commit would suppress it in
exactly the case it exists for, a commit claimed that never landed
`[LAW:no-silent-failure]`. A branch is said by `spoken_ref` rather than copied: this is the
one clause of the top level no model wrote, so the instruction cannot reach it, and the
filter in front of the speaker deliberately will not read a bare `feature/narration-tree`
as a path — a rule loose enough to catch it also eats "and/or" and "24/7" and costs each of
them a word. A ref is therefore said where its type already knows what it is, with its
separators as spaces and every word kept, because a branch is named so it can be told from
the others `[LAW:single-enforcer]`.

A push, a branch, or a pull request changes no file and adds no local commit, and Claude Code
writes no `gitOperation` for one inside a heredoc, a script, or a compound command it does not
parse — two commands in five that push, and nearly every `checkout -b`. So the delta reads each
where it does leave a mark, and only for the branch the session's worktree is on, since every
worktree and the terminal beside it share the repository's refs: that branch's own log saying it
was created from something other than the remote branch of its name (a checkout or a rename is
not a branch made), a remote-tracking ref of it whose log says `update by push` since the baseline (a
fetch moves the same ref and logs `fetch`), and, for a pushed branch that is not the one a
remote's HEAD follows, a pull request the forge says was opened between the baseline and the turn's end, allowing the
forge's clock `SKEW` ahead of this machine's. Each is bounded by where the turn's end was captured, never by where
the repository stands when the reading gets to it, so a push the next turn makes is not this turn's. The forge is asked
beside the tree and must answer `SPARE` before the narrator's `PATIENCE` runs out, so a slow forge costs the
pull request and never the commit. Both sources speak in the same `GitChange` values, so a push
both saw is said once. Each baseline is one `delta.baseline` wide event and each reading one
`delta.read`, and each says which index its snapshot started from: the repository's
own, copied; an empty one; or none, because git would not say where the index is. Each
also counts the git commands that did not answer, so a git that timed out reads
differently from a repository with nothing to tell.

A turn told twice has git read twice, each telling against where the one before it left off.
No prompt baselines where the part after a blocked `Stop` began, so every reading also keeps where
it found the repository, and `Compare(again=True)` reads against that instead of the prompt's
baseline: a commit made in the turn's second half — a heredoc commit, which no step records
either — is told with the second telling, and nothing the first told is told again. A first
reading that could not say where the repository stood leaves the second telling without a
delta. Only a turn hands told before is read this way: one whose first `Stop` it never heard
is read against its prompt's baseline, or not at all where no prompt was heard, since the last
reading is then another turn's.

A turn's end is captured in the background, after its `Stop` lets Claude Code go, so the next prompt can arrive while
the capture is still running. The next turn's baseline therefore waits beside every capture under way, inside the
prompt hook's one budget, and the hook lets the next turn begin only once each capture is in or the budget is spent.
A stage still unread then was read inside the next turn and is never told: a tree read late loses the turn's files
and keeps its commits, branch, push and pull requests, and a late read of where the repository stood loses all of
them. `delta.read` says which: `read`, `tree overtaken`, `end overtaken`, or `start overtaken` for a part after a
blocked `Stop` whose start was a capture the next turn overtook, beside `unbaselined` and `dropped`. `delta.baseline` counts
the captures it waited on and those it overtook, and how long it waited. A turn with no reading still takes its
place in the narrator's order, so each telling is paired with its own turn's delta, and turns in a row with none
share one place, so a daemon whose voice never loaded holds no more per turn.

**What the turn asked always plays, once, and the daemon decides whether it asked.** A turn
that ends on a question is waiting on the listener whether or not a hook blocks, so
`open_questions` reads it off the turn itself: an `AskUserQuestion` nobody answered that
nothing but an interruption followed, and what the closing text asks — the turn's last step,
since a question it worked past was answered or did not need one. A dialog Claude went on
past was declined with a message or refused by a hook, as 5 of the 94 unanswered in this machine's
transcripts were; the other 89 were escaped, and ended the turn on the question. `asked_in` is the one reading of a
text for questions, used on Claude's closing text by the narration
`[LAW:one-source-of-truth]`. A question put to the listener outright counts wherever
it stands ("want me to do it?" before two more sections). Where the text ends, an offer
counts ("Say the word and I'll do it."), and so do a choice and any other question, unless
its own list item or run of prose goes on to answer it ("Why did it fail? The cache was stale.") and nothing
later in the paragraph looks ahead to an answer still to come ("Once I have that I'll pin
the interface."). A `?` inside a code block, a code span, a quotation, or an italic aside is
written about rather than asked, one with a word straight after it is in an address or a
name, and one an arrow follows was answered on its line. Those shapes were read off 3,038
closing texts on this machine, and each that decides a case and fits in a fixture is one:
the only real closing that asks itself and answers on the same line is a 794 KB turn.

What the turn is waiting on is one question segment, last, in Claude's own words framed as
"It is asking:" or "It said:", with "(Recommended)" dropped and put through `spoken`. It is
handed to the brain to end on. An
`AskUserQuestion` the turn is no longer waiting on, answered or gone past, is its own
segment in `settled`, there to be opened and never played. `tests/test_questions.py` holds
`open_questions` to no miss and no false alarm over real turns lifted whole out of real
transcripts, under `tests/fixtures/turns`.

**Streaming.** Built for tool calls (`hands.core.progress`). Each call the tail reads into a
running turn is said by what it sets out to do, read off its input and never its result:
a command by the description Claude Code asks for ("run the test suite"), an edit or a read
by its file's name, a search by its pattern only when that is words, and never code: not a
command, a regular expression, or a glob. `AskUserQuestion` and `ExitPlanMode` are not
progress: their hook speaks them as they are asked. The tail hands the calls on as a
`Progressed` event, and none of a turn it read from a file's start, which began before hands
followed it. The reducer gathers them on the `Opened` turn, so a turn that ends drops
what it gathered without saying it, and its result is told instead; its tick lets a burst go as one
`Progress` once no call has come for `SETTLE` seconds, or once its first has waited
`LONGEST` `[LAW:no-ambient-temporal-coupling]`. The relay routes it by
`attention.progress_route`, a table over the focus and the overlay, and records each choice
and what decided it on the burst's utterance: the focused session's is `Working`, played as written at `fyi`
("cc-hands: edit ten files, then run the test suite."). Any other's, and a muted one's even
when focused, is left to the session listing, which says what a working session last set out
to do: the tail of the brain's every request. `coalesce`
folds a session's progress into one telling and drops what a result of the same turn says
better; progress carries its turn's ids for this, since a result reaches the floor only once
it is summarised, after the next turn's calls may have.

Text is gathered the same way, from `MessageDisplay`: each batch of lines Claude Code displays is a `Displayed` event in
the turn its `prompt_id` names, joined to the burst on the `Opened` turn, so a line holds the burst open as a call does
and a long explanation is let go at `LONGEST`, while Claude is still writing it. Lines displayed after the turn's `Stop`
move nothing. Progress the relay routes to be played goes by a queue of its own (`hands.voice.working`), because its text
waits on a summary and a permission request must not wait behind that: the summariser's model says the text as an
imperative phrase, which goes ahead of the burst's calls ("cc-hands: explain how DNS resolution works, then run the test
suite."). Text that cannot be summarised is said as "write something", never read out. A turn that ended while its
progress was being summarised is not played, its result being told instead; the registry says so as the summary is
ready, and the burst's utterance records its phrase, or its failure, which fails the utterance and leaves it said.

A subagent is heard the same way while it works, from its own transcript. The tail knows one by the
`agent-<id>.meta.json` Claude Code writes beside that transcript as it starts it, and follows any started before hands
followed its session from where its transcript ended then. Its calls are a `Progressed` whose `of` is the subagent, an
`AgentTask` named by the job the call that started it gave it: the meta file's `description`, or, for a skill run in a
subagent of its own, which names none, the one `Skill` call its parent is running ("/code-review high 152", said as
"code review high 152"). A subagent a subagent started sits in the same folder, its meta naming that one as
`parentAgentId`, and is heard as the work of the job the session's own call gave the first. A subagent nothing names
is said in the log once and never told as another's. The record its transcript starts from is its job, not its work,
as for its report. The reducer gathers its calls on the `Session`, not the turn, since one run in the background
works on after the turn that started it ends ("cc-hands, its subagent to review the parser change: read tail.py, then
run the test suite."). `coalesce` folds a subagent's progress only with its own, and drops it wherever a telling that
reports that subagent stands (`News.reported`): its work is told with the turn it reports back to, and a result that
does not report it leaves it news.

## Playback: bookmarks and resume

The user barges in on the reading often, to ask which file or to answer something else, and
every interrupted reading must be resumable. So where playback is lives in the daemon,
not in the model's memory (failure modes 8 and 25). The player holds a `Playback`: the
segment on the speaker, and a stack of bookmarks where earlier readings were cut off.

An interruption pushes a bookmark at the segment that was playing. "Go back to what you
were talking about" is `resume()`, which pops the bookmark and replays that segment from
its start. "Skip that" and "say that again" are `skip()` and `repeat()`. "That part" is
the segment playing, or the last one played, and "more on that" is `expand()` on the turn it belongs to.

Pipecat's output transport reports text as its audio plays, and on an interruption only
the text that played reaches the reply the audit log records. pocket-tts reports no word timings, so the
finest position is a sentence. As built (`hands.core.playback`, `hands.voice.player`), a
reading is the run of sentences handed to the speaker since it last stopped speaking, whether
the model's reply or lines said as written. An observer reads it off two processors'
pushes: each sentence as the TTS service makes it, and each sentence's `TTSTextFrame` and
each barge-in as the output transport lets them go; a processor standing in the pipeline
instead takes a barge-in ahead of a sentence's end still in its queue. "Go back" goes back
past the reading the user just barged in on, which is the side answer they are leaving, to
the one cut off before it. Measured live on 2026-10-03 with pocket-tts into
BlackHole: all three sentences of a reply were made by 2.6 s, the first one's text frame
left the transport at 4.2 s as its audio ended, and a barge-in one second into the second
sentence bookmarked the second. `resume`, `skip`, and `repeat` are tools whose call is the
whole reply: hands says the sentences again as written, so a model never retells them from
memory. Those lines enter just ahead of the TTS service, not through the model's stage, so a
barge-in drops them like any sentence not yet played; their reading holds all of them from
the start, so none is lost to going back.

A staged or amended draft is read back the same way, by hands as written: the tool hands
back `{"says": ...}`, and the brain's stage says it once the brain's own words are done, so
a barge-in before then does not lose it. A reply is the whole of what is said only when every
call in it was silent: one refused (`error`) or one that asks a reply puts the model back on.

## Push pointers, pull content

The brain's context window holds the conversation with the user, not session
transcripts. Hook events and played segments are injected as small frames carrying the
session title, the event kind, the spoken text, and the segment id. Steps, records, and
unplayed segments stay in the daemon, and `expand`, `read_session`, and `recall` pull
them. When the daemon starts or reconnects, the brain gets one note listing the
live sessions by title, state, and focus, and never their history; Happy's session
directory at connect is the model for it. The brain gets no note: each request its turn
makes carries the same listing, composed as the request leaves, as a last text block after
the block holding Claude Code's cache marker (`hands.voice.briefing.tail`). The cached
prefix is exactly what Claude Code sent, and its history never keeps a stale listing. The
brain's history is kept small on the way out the same way (`hands.brain.context`): every
tool result more than K turns old goes as `<tool>: <summary>`, a batch every K turns so
the cached prefix changes once a batch, with the summary asked once the result's turn
ends, as a side question that shows the result, forked from the brain's newest main turn
(`hands.brain.asides`), and kept in the summary store by the result's content. Each batch reached
is one `context.stubbing` event, naming the calls that go as a line from then on (`stubbed`) and those
that go whole because no summary had been said of them by then (`whole`), each counted; and its compaction is asked for what a voice
session keeps rather than what a coding session does. A restart does not start the conversation over: each brain holds its
session in `conversation` in its config directory, and the next one resumes it while Claude Code still has its
transcript, so a restart, an upgrade, or a change of model goes on from what was said, its length kept by that same
compaction. A start that fails lets the conversation go, so the next starts from scratch rather than failing the same way. It runs with `--system-prompt-snapshot off`, so a resumed conversation is sent the instruction this hands
writes, not the one it began with. This is the single decision that avoids
most of Happy's trouble: it pushed history in and could not pull, so it needed a
bootstrap dump, an eviction policy it never wrote, and a window that only grew.

How full that window is comes from the wire too (`hands.brain.usage`): the brain's
`context_usage` tool reads the usage the API reports on each reply's `message_start` and
`message_delta` frames, which reach hands before Claude Code has them, so the figure holds the
main-conversation request the tool was called in. Claude Code's own token figure in its system
reminders stays fixed across a conversation (15000000, hands-misc-itx.xak) and is not it.

The one thing that must be preserved for "give me the details of that part" to
resolve: every segment carries the `uuid`s of the records it summarises. "That part"
is then a lookup rather than a fuzzy search back through what was said.

## Sessions: membership from files, state from events, liveness from the OS

Three facts about a session have three different sources, and the registry derives
from all three rather than storing any of them twice `[LAW:one-source-of-truth]`.

- **Membership** is the set of files in `~/.hands/sessions/`. The daemon writes one from the spool at
  `SessionStart`, or at the first hook of a session that fired none, rewrites its
  transcript when a hook names where Claude Code moved it, and removes it at `SessionEnd`. The daemon sweeps the directory once
  before its models load and every 2 seconds after (`hands.sessions.liveness`). A file
  whose process is running becomes `Attached`, which registers a session the registry
  has never heard of in `Idle` and changes nothing for one it knows: a hook heard first
  knows more than the file, so a sweep and a hook can land in either order. A hook's own
  file, written just before it posted, is `Located`, which moves a session the registry
  knows to the transcript it names. A daemon
  restart therefore loses nothing: its first sweep lists every session the last run
  listed, before a word is spoken.
- **State** comes from the reducer applied to hook events since the daemon attached.
- **What Claude Code says the session is doing** is the file Claude Code itself keeps
  for every interactive session, `sessions/<pid>.json` in the config directory that
  holds the session's transcript: `status` is `idle`, `busy`,
  `waiting` (with `waitingFor`, `permission prompt` or `input needed`), or `shell`, and
  `statusUpdatedAt` is when it was set, in epoch milliseconds. A `!` command reports
  `busy`. `shell` is written in place of `idle` while a background bash task the session
  started still runs: the session is at its prompt, no turn runs, and hands
  holds it as `Idle` with that status, so everything said below of `idle` holds of it. `hands.sessions.statusfile` reads every listed session's file ten times a
  second and applies a `StatusReported` each time its stamp differs from the one the registry holds, so a status set
  again to what it was, or an idle, busy, idle between two reads, is still heard. A
  status or reason hands does not know arrives as an unknown variant and is logged,
  never read as idle. A file that names another pid or another session is refused. A status
that has gone unread for `UNREAD_SECONDS` (2 s) once owed is logged as an error, and not again until one is read: without
it a turn stopped with Escape, which fires no Stop, is never heard to end. Until a status has been read, it is owed from
the first prompt of its process, as the registry heard it (`Unreported.prompted`), whatever the file holds: before it,
Claude Code may still be bringing the session up. Once one has been read, it is owed from the first read that goes
without it (`status_owed`). The wait is the process's, by session id and pid, so a session that moves into a worktree is
waited on once, and one resumed in another process afresh. The
  registry holds it as the session's state, `Idle` or `Running`, and only a status read
  moves a session between them. An `idle` ends the open turn, however the turn was
  stopped, with no case for any one way of stopping it. A prompt whose turn is open and
  unread was cancelled by an Escape during its hooks, which sets `idle` ~70 ms later, or
  taken and stopped before the tail read its record: either way its turn ends here, and is
  told as itself only if a record says it ran. The session is `Idle` at once. Claude Code sets `idle`
  before the transcript says how the turn ended: an Escape's interrupt record is
  written 37 ms after, and an Escape'd turn's Stop can fire after it. So the turn is
  kept `Untold` and is told, once, at the first of five events: its Stop
  (told with the reply the Stop carries), its interrupt record (one naming its prompt), a turn after it
  opening (told before that turn's baseline), the session ending, or a reading of the
  transcript through `UNTOLD` ms past the `idle`'s stamp, which is what tells a double
  Escape that leaves no record. That wait is on Claude Code's clock: each reading says how
  far it read (`Read`), stamped before it opened the file, so a transcript hands reads late
  delays the telling and never leaves the record out of it. Claude Code sets `idle` only once a Stop's hooks have returned, and the
  daemon answers a Stop's hook only once the Stop is decided, so a stopped turn is normally ended by its Stop. A Stop under an
  id no record read yet names is held until one is (`Holding`), for at most `STOP_HOLD_SECONDS`; past that its hook is let go
  and the Stop still tells its turn once a record names it, or is a line once the transcript is read through it without one. It sets `busy` before a prompt's hooks run, so no `idle`
  read after a prompt is applied predates it. A single Escape that flushes a queued
  message sets `busy` again, not `idle`. The
  ordering holds only if a file is read at the moment its report is applied, so the
  reader reads each session's file lazily, looked up by id, once the report before it
  has been applied.
- **Ends nobody heard.** One process holds one session, so a running process's
  *holder* is the newest file that names it and passes the start-time check. A file
  whose process is not running is `Died`; the holder is `Attached`; any other file on
  a running process is `MovedOn`: a `/clear`, a resume, or a `/branch` inside the process whose end
  hook never arrived, which ends without a word and has its file removed. A session's
  file is removed as its `SessionEnd` is heard, before it is applied. It is judged only when its file was also gone
  at the sweep before, which leaves the end hook two seconds to say how the session
  ended: then it is `MovedOn` if another session holds its pid and `Died` if none does. The sweep takes the listed sessions before
  it reads the directory, and a session joins only after its file is written, so a
  session joining mid-sweep is never taken for one whose file is gone. A file whose
  pid no macOS process can have (outside 1 to 99999) is reported and removed as it is
  read, like one that does not parse, so the kernel is never asked about it.
- **Liveness** comes from the kernel: each file's pid is asked when its process started
  (the `kern.proc.pid` sysctl, about 10 µs a pid), every sweep. A session waiting for input is silent for hours and alive; a session in a
  tool loop is never silent. Silence measures nothing. A process counts as the
  session's only if it started before the file was written, so a pid reused by a later
  process reads as dead. A dead one becomes `Died`: the session is `Gone`, a waiting
  permission hook is let go, the file is removed unless a new process has rewritten
  it, and "The session cc-hands is gone" is spoken, once. A session this run never
  listed, such as one that died while the daemon was down or before a reboot, has its
  file removed without a word: the user was not told of it here.
- **Ends** arrive through `SessionEnd`, whose `reason` says who ended the session.
  `/exit` and a double Ctrl-C report `prompt_input_exit`, `/clear`
  reports `clear`, and a closed terminal reports `other`. An end the user
  chose at the keyboard is not spoken; `other`, and any reason hands does not know, is
  spoken as gone, the same sentence a dead process gets.

`list_sessions` offers a session while its pid is alive, labelled with its project and
name, its state, and whether it is the focus.

## Session hosts: sessions on other Macs

A session on another Mac is computed where every input to it is. Its hooks, Claude Code's status file and transcripts,
and its process are all on that host, and the registry moves a session only on a status read and orders Stops by
transcript reads. So the host runs the same session parts `hands run` does, and tells the hub the result
`[LAW:one-source-of-truth]`. `hands host` (`hands.daemon.hostrun`) composes the hook server and the display route, the
sweep, the status and transcript reader, and the progress ticker, with no voice and no narrator. It adds a `Reporter` and
its heartbeat. It refuses a home `hands run` holds, and a home that joined no hub. It restarts on the restart signal as
the run does, exec'd in its own place, so `hands restart` and `hands update` reach it.

- **Enrollment.** `hands enroll NAME` on the hub makes `~/.hands/hosts/NAME.token` (0600) and prints a join code. The
  code carries the hub's address, the host's name, the token, and the hub's certificate (`hosts/hub.pem`, made once and
  kept ten years). A `hub.pem` whose certificate and key cannot be read, or do not match, refuses the hub's start and
  every enrollment: once it is removed, the hub makes one anew, and every host joins again. `hands join` reads the code from the terminal or a pipe, never an argument, and writes
  `~/.hands/hub.json` (0600). The host trusts that certificate alone, with no hostname check, so any address it reaches
  the hub at works, on the LAN or a tailnet. A host's name is one DNS label, and the hub's own name, the first label of
  its hostname, is never enrolled.
- **The wire** (`hands.sessions.hostreport`) is a websocket over TLS on port 47617, at `/hands/hosts/NAME`, with the
  token as a bearer and the connection's id in `Hands-Connection`. The hub admits a host before the upgrade, and refuses
  one by status alone (`hostlink.Refused`), which the host reads as it reads a close code: 400 for a request no host of
  this hands makes, and 401 for any host it does not admit, one whose enrollment it cannot read among them, so a
  stranger learns nothing of which names are enrolled. Its own `host.connection` event says why, failed where the fault
  is the hub's. It
  rereads its store every sweep, so a host unenrolled is closed within one. Each connection opens with a `HostSnapshot`
  of every live session. After that,
  a `SessionUpdate` is sent for each session that stands otherwise than this connection was last told, and a
  `SessionEnded` for each that ended. What is sent is the difference between now and what was sent, so nothing is
  queued: a new connection starts from a snapshot of now. A session is its id, cwd, name, and `HostStanding`, which
  says a held dialog by the kind of answer it waits on and the request an answer names; a standing of a newer hands is
  read as `UnknownStanding`, and its session kept. The Reporter is woken by the
  registry's `changed` and every sweep, since a `/rename` changes nothing the registry holds. What a hook said in full
  stays on the host.
- **Order.** The hub orders reports by `HostOrder(epoch, n)`: one counter of the connections it accepted, and each
  report's place in its connection. Of two reports of one session, the later in that order is current. The hub's own
  host reports through the same `Listener`, over an in-process `channel.InProcess`, so every session the hub knows of
  reached it by one path `[LAW:one-type-per-behavior]`.
- **Closing.** Each end closes a connection saying how it ended, by a `hostreport.Closing`: a `CloseCode`, and a reason
  cut to what one close frame carries. The host reads the code alone, never the reason: the hub stopped, is starting
  again, refused to start, or failed, its reading of this connection among what fails (`hostreport.failed`); the host
  was unenrolled, or a later connection as it replaced this one; a frame was not in the wire's shape (none of that frame
  is read, and what came before it stands); or the host's agent stopped or failed. The hub reads nothing sent after its
  own close. Each end pings the other, so a silent peer is found dead (`hostlink.PING_SECONDS`); the host hears its
  hub, pings and close alike, only while it awaits the connection's end, which the Reporter does for as long as it
  reports.
- **Delivery** has one owner on the host, `Delivering`, and five states (`hands.sessions.delivery`). `Connecting` and
  `Reached` are what they say, `Reached` since the hub admitted the host. `HubStopped` is a hub that said it stopped,
  and it lasts through failed attempts and the agent's own restart, on that hub: the heartbeat names the hub it is of,
  so an agent on a hub joined since reaches it afresh (`hostrun.resumed`). An agent reads the hub its home joined as it
  starts, so `hands join` on a host whose agent runs starts that agent again, onto the hub just joined. `HubRestarting` is one that said it is starting
  again, which lasts as `HubStopped` does for as long as a start takes at most. `Unreached` is a hub refused, failed, or
  never reached, or a connection that dropped before it stood `delivery.STOOD_SECONDS`, twice the ping, which never
  delivered: one admitted as the hub was unreached ends nothing, so the hub is unreached since it first was. Every attempt waits before the next, longer as attempts keep failing; only a connection that ended as the
  hub stops or starts again, or that stood until the network dropped it, is followed by the shortest wait, so two
  machines joined as one host, or a path that drops each connection, reach the hub less and less often. While delivery
  is `Unreached`, each hook's event says why it went no further. The hook is still applied to the host's registry, and
  the next snapshot carries it. A decided permission reply is sent as decided. A host that joined a hub and whose
  `hands host` never ran keeps every hook in its spool, read once it runs.
- **The heartbeat** says which hands wrote it (`"writer": "run"` or `"host"`; a file with no writer is the run's). A
  host's agent's `Status` holds a `HostAgent`, its delivery state and no audio, so `hands status` and the tmux segment
  say whether it reaches its hub. `judge` reads both kinds by one lifecycle.

Until the hub's registry takes them, each report is a `host.report` event in the hub's audit log, by session and
standing, never a path or a token.

## Focus, drafts, and other state that stays out of the model's head

Models are unreliable at holding "which session we are talking about" and "I am
mid-draft" across a long conversation, and both failures are expensive. So both live
in the daemon as typed state and the tools default to them.

**Focus** is `SessionId | None`, or `Unreadable` when its file cannot be read, kept in the home's `focus` file (`hands.sessions.focus`)
and read at each use. In a voice turn, every tool that acts on a session accepts the omission of its
`session` argument as "the focus" (`hands.voice.braindoor`), and a session it names wins
over the focus. "Switch to cc-hands" is `focus_session`, with no confirmation. A
session whose turn or question hands tells becomes the focus too, so the reply that
follows reaches it (`hands.voice.refocus`). It moves as the model takes the telling,
after the user's words that came before it, so those still go to the session they
were meant for: the brain's stage moves it before it asks. A barge-in while it plays stops
what is heard, not the move. A session that has ended is never focused. The brain is told
the focus at the tail of every request, and `list_sessions` gives it too, so hands, not the
prompt, answers "which one did you mean".

**Drafts** are per target: `NoDraft | Staged(text, resolutions)`. The readback is
generated from the stored resolutions, never from the model repeating itself:
"Draft for cc-hands, reading 'auth middleware' as `authMiddleware.ts`: refactor the
auth middleware to use the new token helper." An amended draft is read back whole, as it
will be typed; past sixty words, only its sentences that changed are, as they now read.
A draft is staged, amended, discarded, and sent with `send_draft`, as the Type effect;
`send_command` and `interrupt_session` emit the same effect with a `Command` or the Escape
`Key` (`hands.core.keyboard`). fritter holds the session's
pseudo-terminal and `Typist` types into it over a unix socket, so there is no window to
find, no focus to steal and no macOS permission to ask for. A send appends a `Typing`
audit record before it types, and a `TypingFailed` with the same effect when the typing
fails, so "did it send something I didn't approve", and "did it arrive", are answered by
one file.

## The summary store

A project's backlog is too large to read raw into a spoken conversation: 132 open links
tickets are ~145K tokens through `lit show`, and one summary each is ~3K. So
`read_backlog` and `read_ticket` serve a summary per ticket from the summary store, and
the ticket's own words only when asked (`full`). The backlog is read fresh from lit at
every call (`hands.sessions.backlog`); the store holds only summaries. It is asked for alone:
`lit ls` says which tickets are unfinished and where each is, in the order lit lists them, a listing by id
says what lit did with a parent it names and does not list, and the same listing by the
listed ids as yaml gives their words, title and description from one document (`read_described`), which only what is said of
the backlog needs: a leveling on the backlog page reads the tree alone (`read_backlog`). The
runs are made one after another, so a read that fails leaves no lit of its own running. So a
read costs what the backlog holds, and the voice tools' count of the work done beneath an epic
the ids of its closed children (`read_done`), never the rest of the workspace's history: `lit export`,
which writes every ticket, comment and event, had passed the 16 MiB hands reads of lit in
projects with a long history. Only what no listing holds is read from the export
(`read_workspace`): what was said on a ticket, which `read_ticket` hands over with `full` and
a note on the backlog page is settled by, and when and into what a ticket was closed, which
`hands file-tickets` reads beside them.

A summary is keyed by a digest of what it was made from (`hands.core.summaries`): the
summariser's instruction, the thing's own text, and the summary of each thing under it.
The tree is the backlog over its tickets with no parent in it (epics, loose tickets, and
follow-ups filed under a closed ticket), each over its children: lit's listing holds no
closed ticket, and no epic whose every ticket is closed. Editing one ticket changes its key and its ancestors' and no other,
and stops rising at the first summary that comes back unchanged; a rerank or a status
change changes no key; an edit to the instruction changes every backlog key (a turn's key
is its identity, below). The rows live in
`<home>/summaries.db`, one table, never updated.

Summaries are made off the voice path by one task (`hands.voice.summarising`). A
backlog is wanted at start for every live session's project and again at every read;
the task asks the summariser for what is due, twenty things to a call, leaves before the
parents keyed by their summaries. Each pass is one `summary.backlog` event: how many
things the backlog has, how many were known, said, and still missing a summary at its end, its rounds,
calls, failed calls, and stray reply lines, and the things a reply left out (`left_out`) and
what each failed call raised (`errors`), and, once lit has answered, whether it has a workspace there (`tracked`). A
directory lit has none in — `lit init` never ran, or it is in no git repository — has no
backlog: its pass is ok, `tracked` false and every count zero, and `read_backlog` answers an
empty backlog with `tracked` false. A pass fails with lit's error when the backlog could not
be read, and with the last failed call's error when one failed, either kind of pass. A tool
never waits on it: a thing with no summary yet is served by its title and counted in
`unsummarised`. Measured 2026-09-29 on this repo: 52 summaries in 5 calls and 45 s cold,
0 calls and 0.16 s warm.

A session is served the same way. `read_session` splits the whole transcript into turns,
one per request (`hands.core.turn.turns`), and hands over the newest forty with a summary
for each finished turn, or its request while the summary is missing; `before` pages back,
and `read_turn` pages one turn's steps from a mark. A finished turn never changes, so its key is not its text but its identity
(`turn_digest`): its first record's id and how many things happened in it, under no
instruction. The turns are wanted at each read and said by the same task, one `summary.turns` event per pass, which
skips what was said after it was queued (`known`) and counts what it asked, said, and failed on. Whether the last turn is finished is the
registry's to say, and only `Idle` or an ended session proves it: an `Unreported` one may
be mid-turn.

## The brain's tools

```
list_sessions()
read_session(session, before?)   read_turn(session, turn, since?)
read_backlog(session)            read_ticket(session, ticket, full?)
focus_session(session)
end_session(session?)
interrupt_session(session?)
send_command(session?, command, args?)
stage_draft(session?, text)      amend_draft(session?, text)
discard_draft(session?)          send_draft(session?)
answer_permission(request, decision, message?)
answer_question(request, answers)
find_path(session?, query)
catch_up(minutes?)
recall(query, since?)
expand(session, part?)           resume()
skip()                           repeat()
stay_silent()
```

The boundary rule: the tools route, name, and read session records and summaries.
None writes to a repository, and the conversational model is never handed a file's
contents. The daemon does read what a session changed, through its transcript and its
git delta, because summarising results is the job; the summariser sees diffs so that it
can describe them. `find_path` returns paths from `git ls-files` in the
target's `cwd` so that a spoken "the auth middleware file" can be resolved to a real
path in the draft; it returns names, never contents. `catch_up` and `recall`
read the daemon's own audit log. Give the brain an edit tool and it will
eventually decide that editing the file is faster than routing the user's request; the
surface above is the whole surface `[LAW:no-mode-explosion]`.

`stay_silent` is how the model declines to answer words that were not addressed to
it, taken from Happy's `skip_turn`. Push-to-talk rarely needs it; the wake-word trigger,
which opens the mic without a hand, does. It does not end a turn that did something, because by voice silence after
work reads as nothing done, or as a crash. A turn the user asked and did not speak over has acted when it called a tool
the model goes on from, such as `send_draft`, or one that is not hands' own, such as Bash. If its closing reply has no
words and calls only `stay_silent`, and no readback of hands' is to follow, the brain's stage (`src/hands/brain/stage.py`) does not hold it: it sends the
request on with a note that the brain acted, that the user has heard nothing since, and that it is to say in a sentence
what it did. It does this once; a second `stay_silent` in that turn is held, and the turn ends failed. The brain's
history keeps neither the note nor the failure, only its silence, so its next turn is told what the user heard instead. A turn hands
itself asked the brain to tell, such as a session's finished turn, and a turn the user spoke over may still close on
`stay_silent`. The turn's `voice.turn` event counts each refusal as `silence_refused`.

**The prompt.** The brain's prompt is `voice/brain_instruction.py`. It says when to
reach for a tool, and the tool's docstring says how to use what comes back; it names only
tools the model is given, so each planned tool's ticket adds its own line. A quoted wrong
reply is copied almost word for word (measured against Qwen on 2026-09-26: "The docs site is
idle, so it can take this" came back as "The auth refactor session is idle, so it can take
this"), so a wrong reply is quoted only when nothing could pass by copying it, and a
plausible one is described as an action instead.

`send_command` exists so that `/clear`, `/compact`, and `/model` reach the target as
commands, with their sigil intact. `stage_draft` text always has a leading sigil escaped. The two never share a code path that inspects the first character; the
`Input` variant already knows. Claude Code reads three sigils at the start of a
prompt: `/` a command, `@` a file mention, `!` shell mode. Behind a space each is
plain text, so `Text` is always typed with a leading space, whatever it starts with,
and its newlines stay inside the prompt because fritter pastes it.

**Starting a session.** The brain's `start_session` tool starts one, as its `hands:start` skill says
(`hands.sessions.startsession`); only the brain has it, since finding the folder takes a shell. The daemon runs it, in
the environment hands was started in, which is the user's: the brain's shell holds an environment hands made the
brain's, without the user's credentials, so a session started from it would not be the user's. It runs hands' own
`claude`, the shim in its bin, in a new window of the tmux session named for the folder, made when there is none, through
`/bin/sh` that leaves out what fritter's tap and a Claude Code session give the processes they run, since a tmux server
already running gives a window its own environment, which holds a session's when the server was started inside one; the
home the session reports to is given its window by name. It is launched trusting the folder's project MCP servers
(`--settings` with `enableAllProjectMcpServers`), as the dialog's "use this and all future MCP servers" would, since that
dialog holds a session before it can join; one the user turned down stays down. The tool returns once the registry holds
a session whose process the window started, so it can be staged for at once, with its id and pane, or an error saying
why: the folder is no whole path, no tmux, `claude` ended first (how, as tmux says), it has not joined in 30 seconds, or
it joined outside fritter. A pane is named with its tmux server's socket, as list_sessions names one, since a pane is
found only on its own server. One not joined names its pane, and the first screen Claude Code holds it at as its cause
where the state that `claude` runs on, by the environment its process was started with, says it has not been through
that screen: its onboarding, then the folder's trust question (`hands.sessions.claudestate`); never what the pane shows. A session started has been told nothing: what the user wants of it is
staged and sent as any prompt is. Each start is a `session.start` event.

**Closing a session.** The brain's `close_session` tool ends the sessions it is given, all together, as its
`hands:close` skill says (`hands.sessions.closesession`). It sends each session's `claude` SIGTERM, which Claude Code
ends on as on a closed terminal, firing SessionEnd, unless the liveness sweep's judgement says that process
no longer holds the session (it ended, its pid was reused, or a /clear moved it to another session); then it waits until
the registry no longer lists the session, 10 seconds at most. Whatever ran that `claude` goes as it
would at a terminal: a window hands opened ran nothing else, so tmux closes it, and a shell the user ran it from gives
them their prompt back. A close is asked one of two ways: `named`, which ends the session whatever it is doing, or
`done`, which ends it only at its prompt with no dialog up, no turn opened, and no background shell or subagent running, and
otherwise leaves it, saying what it is doing. The registry's state is read as the close runs, so a session that began a
turn after the brain listed it is left alone, even before its busy status is read. Each close is a `session.close` event.

## The audio side

**The gate is the turn boundary and the mute.** Pipecat's turn strategies act on
voice-activity frames, so the gate is the VAD: every gate write reaches the pipeline in-band, as a
`GateWritten` frame ahead of the audio frames captured under it, and the clip owner
(`hands.voice.clipowner`) pushes the VAD frames where those writes open and end a turn, numbering each clip, so
the turn the strategies see and the audio every model hears are cut at the same point. The gate's sole
writer and each input's capture enqueue their writes and frames under one lock (`FloorControl.captured`),
so a frame whose gate was read before a write is delivered ahead of it, whichever thread captured it.
A turn's outcome is not a gate state: the gate records, in order,
the outcome of every turn it has ended, sent or discarded, and each write carries that record. The clip owner
ends its clip at the write that extends the record, with the `fate` recorded for it: no turn waits on a frame
to end, so a phone gone quiet or a call hung up still sends its clip. One write can end several
turns: the open clip ends first, and each other turn ended with no frame captured while it was open,
which the owner pushes as `TurnUnheard` and records as a `turn.unheard` event, so every turn the gate
ends is either a clip or unheard. The gate is also the mute: microphone bytes become silence
of the same length unless a turn is arming or open, or the place listens. Frames flow at full rate either way;
only their content changes. The microphone opens on the press, and a clip's audio
begins there, so words said before the press means talk are kept; they are thrown
away if the press turns out to be Shift. The clip opens the turn, so the floor is the
user's from then on, and the release ends it and is final. The turn's cut is the
interruption that flushes queued audio, cancels the reply still streaming from the
model and its calls in flight, and settles a line said through the player's `heard()`
as cut off. That is barge-in.

When a turn barges in is the trigger's that opened its clip (`turn_start` in
`hands.voice.trigger`, enforced by `TriggerTurnStart`), and each clip carries that trigger
from the gate's write that opened its turn. A clip the user's hand opens, by push-to-talk at the
desk or the phone, barges in as it opens, Pipecat's VAD start: holding one and letting go with
nothing said is how the user stops hands. A clip the voice opens, the wake word's or
conversation mode's, barges in only once words are heard in it, because the desk hears through the
echo canceller, and a cough or a door opens a clip too. The streaming model
(`hands.voice.streaming`, NVIDIA's Nemotron Speech Streaming paired with Nemotron 3 Diarization
on MLX, one session for the run, fed only the clips) decodes silence, hiss and clicks to no
words (`tests/test_streaming.py`), and the canceller (`hands.voice.echo`) takes hands' own voice
out of the sound before the clip owner hears it, so the words it decodes are a person's: the first of them
barges in, while the clip is open (`SpeechHeard`, pushed by the clip owner alone, and only for the clip
still open); one the recognizer holds until the clip closes, a short "no", barges in as it closes, on the
words the transcriber heard in it. On the recorded takes (`tests/echoscore.py`) far-end single-talk cuts nothing off,
and a person's line barges in within two seconds of its first word, or is heard whole as the clip closes
(`tests/test_streaming.py`). Such a turn
cuts nothing off, so nothing has to be
undone: until it barges in, nothing behind the user aggregator hears that the user started
speaking, so the reply on its way plays on and runs on a tool's result as if no turn
had opened, while Floor holds what hands tells of the sessions from the clip's opening.
A barge-in can land while the turn's words are still on
their way to the model, so they are uninterruptible: an interruption stops hands, never
the user. And the user aggregator takes none of them in until the assistant aggregator,
at the end of the pipeline, says the reply the barge-in stopped is written as
cut off (`BargeInWritten`), so the audit log reads that reply ahead of the words that cut it
off, and the brain's stage takes the barge-in ahead of them, however close behind it they come. Every turn is a `UserTurn` line on the audit: how its trigger had it barge in, how
long after it opened it did, or that it never did, and how long after the first word of the
speaker who barged in. A turn ends once the clip owner is done with every
clip it took in (`ClipsResolvedTurnStop`): a press while the last clip is still being
transcribed joins that turn, so no clip's words are left out of it. Nothing else ends
one: Pipecat's user aggregator would end a turn itself after 5 s with no speech and no
transcript, which a slow or queued transcription outlasts, so that timeout is set to
never (`user_turn_stop_timeout` in `build_voice`). What bounds a turn instead is the clip
owner: a transcription that has not returned in a minute, or in the clip's own length if
that is longer, fails, said aloud like any other failure, and that resolves its clip
(`TRANSCRIBING_SECONDS`).

**The mute is decided where sound is captured, and the speaker's echo is cancelled.**
Measured on 2026-09-14 with MacBook Pro speakers and microphone: the interruption stops
writes to the speaker within a few milliseconds of the press, but what was already
written stays above the room's floor at the microphone for about 185 ms, and Whisper
turned that tail into a word ("Wow.", "Well.", "What?") in every run where nobody spoke.
A Pipecat input filter could not stop it, because it runs when the event loop reaches a
frame, tens of milliseconds after capture. So `hands.voice.microphone` replaces the
local transport's two halves, joined by the echo canceller of the streams open
(`hands.voice.echo`: DTLN-aec, `hands.voice.dtln`, a neural canceller run with TFLite). Each reopen opens the new
pair of streams on a new canceller, which learns the new room from nothing. A stream
still calling back after a reopen reaches only the canceller it was opened on. The `Speaker`'s stream is a
`Playout` fed from PortAudio's callback: the device takes 20 ms whenever it needs it, what
was written and then silence, and the canceller is given exactly that, on the device's
clock. Told what was written as it was written instead, the reference moved against its
echo after every silence by where a reading's first write fell between the two devices'
callbacks, and the echo path had a new delay to read at the start of each. A write fills at most 140 ms of
waiting sound as the device makes room, as a blocking stream's write fills its buffer. The `GatedMicrophone` hears every buffer through the
canceller in PortAudio's capture callback, whatever the gate says and at either place, so the
canceller keeps learning the room. The callback then lets the buffer through only while
the gate is open to it. If the canceller raises there, the pipeline is ended and the run with it,
instead of PyAudio aborting the stream and leaving hands deaf. The canceller
wants one frame of reference for every frame of microphone, as a device that plays and
records at once gives them. The two devices keep clocks of their own, so the canceller
holds what the speaker's device took, and each 10 ms of microphone takes the next 10 ms
of it, or silence when there is none. How much is held is how far the reference is delayed against its
echo: the speaker starts before the microphone at a reopen, and its clock may run fast,
and reference held through a whole second that no microphone frame needed, but for one
spare buffer, is slipped. Whether hands' voice reaches the microphone at all is the
canceller's to read too (`EchoPath`), off the last 2 s of capture against reference, four
times a second: in headphones, or with the speaker muted, nothing does, and a canceller told of an echo that is not there still
takes out what it takes for one. A reading is evidence about the stretch
it read, so the path is unread as a canceller starts and again after 3 s of hands playing
nothing, there once a stretch carries hands' echo, and none once a whole stretch of far-end
single-talk, the microphone quiet, reads none: under a person's voice, an echo well down reads
like none, and says nothing. Only a path read there has the canceller's output heard, and the delay it read is the one DTLN-aec reads the reference at; unread or
none, every buffer is passed on as captured, so a person barging in on a reply's opening in
headphones is heard unducked, and at the desk a reply's first half second is heard
uncancelled, a second or more where the microphone or speaker opened mid-reply. Each reference says whether hands' voice may be in it (`Reference.reached`),
false only where the path read none, which
`clips.voices` reads. Each
microphone stream let go of is one `microphone.let_go` wide event, carrying how many frames
its canceller heard, how many of those had nothing playing, how many it dropped unheard
because the microphone had stopped taking them, how many it slipped, and how many it
passed on as captured with hands' TTS playing, read none and unread; each speaker stream let go of is one `speaker.let_go`, carrying how
many frames its device took, how many of those had nothing written (underrun), and how many
callbacks PortAudio flagged underflowed. Each synthesis, one sentence hands' TTS made, is one `speech`
wide event once its end comes out of the device behind its last byte: how long of it the device played
and the phone was handed; the underruns inside it, how many and how long the device found nothing written
between two of its bytes, which a listener hears as crackle; the callbacks PortAudio flagged underflowed
inside it; and how its making ended, `made` with its `rtf` (how long the TTS took to make it over how
long it plays), or `stopped` before the TTS was done. A sentence made whole and cut by a barge-in as it
played is `made`, with less of it played than made; one the TTS said it failed is a failed event. An underrun under an rtf above 1 is a TTS that fell behind; an underrun under a low one is
delivery. Every frame the microphone pushes carries the same sound as it
was captured, before the canceller (`GatedAudio.capture`), and the clip owner keeps it for the
frames a clip is made of, so each clip's `clip` event says its mean power in dBFS
on both sides (`levels.captured_dbfs`, `levels.cancelled_dbfs`): a transcript made of the
reply's echo left over reads loud captured and quiet cancelled, one of the room with nobody
speaking reads quiet on both. A level is null for digital silence, and at the phone,
heard through no canceller, the two are equal. Measured on
2026-10-03 through this transport: about 27 dB of echo removed. A press mid-reply with
nobody speaking left no word of the reply in 8 clips of 8, where the raw microphone made
one in every clip. "Stop. What time is it?", said from 50 ms after the press, kept
"Stop." in 8 of 8. The mute this replaced held the microphone shut until the reply's
sound had died away, and lost that first word in 8 of 8.

**One owner cuts every clip, and each model is a listener on it.** The clip owner
(`hands.voice.clipowner`) cuts and numbers each clip where the gate's counts move, and gives
every listener (`hands.voice.clips.Listener`) the same samples of it in capture order: what
the clip kept from before it opened, each frame while it is open, and its end. A listener's
slow work, while the clip is open or after it closes, is a hearing the owner runs on that
listener's own lane, so a slow listener holds up only itself, under a bound of a minute
from when the listener returned it.
Each hearing is one `hearing` event: the listener, the clip, what it heard, and whether it
cut hands off, which only words that clear their speaker, heard while their clip is still open, do. The
transcriber is given each spoken clip the gate sent, whole, in the order the clips ended;
each clip, spoken or typed, is one `clip` event, from its end to its resolution: what opened
it, what the gate did with it, how long and loud it was, and what its transcription came to.

Each live word carries the speaker who said it (`hands.voice.streaming`): NVIDIA's Nemotron 3
Diarization, a Streaming Sortformer, paired with Nemotron Speech Streaming in mlx-audio's speaker
streaming session, one session for the run, a listener on the clip owner. It hears exactly the
audio the clip is transcribed from, as it is spoken. The diarizer decides who is speaking in
each 10 ms frame, and the session masks each speaker's frames into a recognizer stream of that
speaker's own, so a word comes out of one speaker's stream. The diarizer's arrival-order speaker
cache carries who has been heard from clip to clip, so speaker 0 is the first voice of the run in
every clip; a new session would number everyone from 0 again. A speaker's stream is stepped
only in the chunks the diarizer hears them in (`HANGOVER_CHUNKS`, set by `scripts/measure-hangover.py` on
AMI turns that end in silence): stepped on past them, on frames masked to zero, it ends more turns
on words nobody said. At the clip's end the session is fed silence until the diarizer has
committed the clip's last chunk, and every speaker's stream is closed on one chunk of silence as
the model hears it, so a clip's last words are decoded in it and none in the next. Each
clip the gate sent or dropped settles as one of the listener's `hearing` events: its fate, and
each speaker's words in it. The pair is fetched and loads as the stream line's first work
(`streaming.loaded`), so the voice can start while the pair loads and clips spoken meanwhile are
heard behind it. Models that fail to load, or decoding that fails, fail the end of that
clip and every clip's after it, with why.

MLX is not thread safe, so the process runs it on one thread (`hands.voice.mlxthread`), one piece
of work at a time: every model's load, and every graph a model evaluates, Whisper's, the pair's,
and both Smart Turns', the desk's and the phone's. A model's weights are fetched into the hub's
cache before its load is given there, and the load reads the directory fetched, never the hub, so a
download holds up only that model. A model's own order
is kept by whoever gives its work: the stream line hands each load and decode over and waits for
it, so the MLX thread holds at most one piece of the pair's at a time; Whisper's clips are heard
one at a time on a line of Whisper's, each decode a piece of its own; and Pipecat judges each Smart Turn verdict on the executor
the analyzer gives it, which is the MLX thread. A function that runs MLX takes an `OnMLX`, which
can be made only on that thread and is handed to each piece of work there for that piece alone, so
MLX asked for with a token of its own anywhere else fails before it begins. Two
threads in MLX at once killed the daemon with a null pointer read in `eval_impl`, as the desk's
and the phone's Smart Turn warmed up together on threads of their own
(promptctl-voice-oalb.8vn). The memory sample (`memory.sampled`) reads MLX's split there too, and
says how much MLX work was waiting, or that the thread did not answer within ten seconds.

A turn's words are what Whisper hears of the clip, sent whole (`hands.voice.whisper`): the sound it hears has hands' own voice
taken out of it by the canceller (`hands.voice.echo`), so every word it writes is a person's, hands' own words said at the same
moment included, and no rule compares them with what hands played. A segment is dropped only as noise: one with no word, one the
decoder looped in, one it only guessed at, one Silero heard nobody speak in. A decode prompted with hands' vocabulary that loops
is heard again unprompted, and the looped segments are recorded as dropped: "the build is green", 1.2 s of it through the
canceller, read three times over prompted and once unprompted. `tests/test_whisper_takes.py` holds it on the twelve recorded takes
of `tests/echoscore.py`, through the desk's canceller and the real Whisper: far-end single-talk, up to the person's first word, sends
nothing on any of them, and each line a person says over hands, as its own clip from the 0.1 s before it, is sent every word
and none of hands'. A reply's opening, heard uncancelled for 0.26 s, is too short for Whisper to write a word from. A silence
longer than half a second, in the lead or in the middle of a clip, is cut to half a second before Whisper hears it
(`Whisper._without_long_silence`, by Silero's frames under the same 0.25 the segment gate drops by): prompted with the vocabulary,
Whisper answers a long leading silence with the vocabulary's own words, sure of them, and the person's are lost. The same takes are
held whole, from their first sample, as a push-to-talk press the person speaks late into, and each sends every word the person said.

hands knows which sentences, in which voice, it played under each 10 ms of what the microphone heard. Its TTS
(`hands.voice.voices.SaidInTTS`) sends a `SpeakingIn` frame ahead of each synthesis's audio and a
`Made` behind it. The speaker cuts that audio into Pipecat's chunks itself, each of one synthesis, so
the sender never joins two, and ends each synthesis it opened with one uninterruptible `Ended`
(`hands.voice.synthesis`). The sender queues both in line with the chunks, and the speaker labels
each chunk of TTS audio it writes with the synthesis whose `SpeakingIn` it last wrote; the
transport's own silence and padding carry none. The playout carries the label to the echo canceller. On the capture thread, the canceller keeps a
10 ms reference only for a frame of labelled, non-silent TTS audio, and None for every other frame.

Every clip is kept on disk by one more listener, the recorder (`hands.voice.recorder`), in a
directory of the run's own under `clips/` in the home, claimed so two runs started in the same
second never share one. Each clip is kept as the pipeline heard it, after the canceller, with
what the desk's speaker played over it. That is the canceller's own reference, kept as the
speaker played it and put in the clip's format only as the clip is written, so the two line up
sample for sample; the phone has none. Beside them go what opened the clip, what the gate did
with it, and each sentence hands said over it, in which voice, with when.

The store is kept under 2 GB by deleting whole runs, oldest first and never the current one
(`clips.pruned`). The size is counted once as the run's directory is claimed and kept as a running
total after that. A clip that cannot be written fails its `hearing` event with why.

**A lost device is followed, not waited on.** PortAudio does not report a device
that disappears. Measured on 2026-09-24 against a CoreAudio aggregate device destroyed
mid-stream, the microphone's callbacks simply stop, a write to the speaker blocks for
good, and the stream still reports itself active. Before this, an unplugged headset left
the daemon running and deaf: the heartbeat said up, the next turn produced nothing, and
Pipecat's 10-second write timeout then marked the speaker unusable for the rest of the run.
macOS moves the default devices the moment the default one disappears, so the
`hands.voice.coreaudio` listener, which reports a change within about 17 ms, is the
signal. The follower in `hands.voice.devices` then reopens the whole transport, in this
order:

1. Both streams are detached, so a write that comes meanwhile is reported unwritten.
2. The speaker is closed before the microphone, since closing it releases the stuck write.
3. PortAudio is ended and started again, since it lists devices only when it starts.
4. Both streams are reopened on the new defaults, and the speaker is made usable again.

It then says `Audio moved: listening on …, speaking on …` through the system channel,
on the new speaker, or posts it if speech is down. Closing a microphone whose device is
gone takes 3 to 4 s, so the whole move took about 5.5 s from unplug to the sentence.
Each move is one `devices.moved` event: the devices it left, the defaults that moved it,
the devices it reopened on and the defaults it read as it did, which the next move is
measured from, and how long the reopen took; failed with what raised where the reopen
did, even when the run was stopping meanwhile.
The next turn ran end to end on the built-in devices. Every step that touches a device runs off the event loop.
A reopen that takes longer than 10 s, or one that fails, stops the run, which reads as down, and the next
`hands run` opens on whatever devices there are. The same path follows a headset plugged in, or a default changed in
Control Center. A side `[audio]` names a device for keeps to it: the follower compares where the sides are wanted
(`hands.voice.devicechoice.placed`, from the defaults and the names of the devices CoreAudio lists) with where they
were as they opened, so a default that moves under a named side reopens nothing. A named device missing at an open is
replaced by the default, and the start or the move says so (`… in place of the missing …`); the listener also hears
the device list change, so the device going reopens its side on the default, and its return reopens it there again. A device is told from its return by CoreAudio's id for it, which a device that left and came back does not keep. A Mac with no built-in microphone (a mini, a Studio) can
lose its only input device. Then the microphone holds a stream of nothing (`NoInput`),
which is opened, started, stopped, and closed like any other. The move is said as
`No microphone: hands cannot hear you. Speaking on …`. A daemon that starts that way
says `hands is up, but there is no microphone, so it cannot hear you.` instead of
failing its setup and stopping. With no stream, no frame reaches
Whisper and no turn starts, so the gate's edge answers a press itself:
`There is no microphone, so hands cannot hear you.` A microphone plugged in later
changes the default input, so the follower opens it like any other move. This is
tested against a PortAudio that lists no default input. A MacBook cannot be put in
that state, since macOS always falls back to the built-in microphone.

**The gate has one owner and several triggers.** `FloorControl` holds the gate, and the gate's
position names who has a press or a clip: `Resting`, `Arming(by)` or `Open(by)`
(`hands.voice.floorcontrol`). Whatever reads the physical world calls `FloorControl.move`, naming
itself, and a clip is ended only by `FloorControl.end`, which the gate lets only the trigger that opened the clip do. The
triggers are values of one type, `Trigger` (`hands.voice.trigger`), not modes of the gate
`[LAW:one-type-per-behavior]`; the gate keeps the one that opened the last turn, and each
turn's `UserAsked` says it:

| Trigger | Down | Up |
|---|---|---|
| `push-to-talk` | Right Shift held alone for 600 ms, in any app, in every listening mode (`hands.voice.pushtotalk`) | released, or open five minutes; a key, click or scroll while it is held leaves the turn open |
| `conversation mode` | in conversation mode, Silero confirms speech on the desk microphone (`hands.voice.deskdriver`) | Smart Turn judges the speech complete, or the silence after it runs past its `stop_secs`, or it is open five minutes; leaving the mode sends it |
| `phone push-to-talk` | the phone page's talk button pressed | released |
| `wake word` | in wake word mode, openWakeWord hears the wake word, "Hey Hands" unless config.toml names another, on the desk microphone (`hands.voice.wake`) | as `conversation mode`'s, once what is asked has started after the wake word |
| `follow-up window` | off or in wake word mode, Silero hears speech start within `FOLLOW_UP_WINDOW_SECONDS` of hands stopping speaking at the desk, with a microphone there (`hands.voice.desk`) | as `conversation mode`'s |
| `phone wake word` | the phone page's detector heard the wake word and sent `wake`, while the phone's listening mode is `wake word` and hands is at the phone (`hands.voice.phone`) | as `wake word`'s, by the same code, followed by the phone's driver (`hands.voice.atphone`) |

The gate's transitions are one exhaustive match over (position, move, trigger), so who may
open a turn, press over one and end one is not a rule each caller keeps. A voice arms only
where hands is, at a place that listens, with nothing pressed or open, and starts only what it
armed; it ends only its own clip. A hand's arm or start over another trigger's clip sends
that clip first, and a place going deaf sends the clip its voice has open; `move` and `end`
return the moves the gate made, in order, for the tones and words that follow each. The gate
tells whoever follows a turn as it opens and ends one (`FloorControl.watch`): the number, who
opened it, and for an end its fate and what ended it, a trigger or a call, so a follower keeps
no copy of the turn that could outlive the gate's.

The wake-word trigger opens the mic without a hand, as `conversation mode` does, and
hears what it hears: the room with hands' own voice taken out by the echo canceller,
while hands speaks as much as while it is quiet, so the wake word said over a reply cuts
it off, except on the Mac's own microphone and speakers, where a wake with hands' voice in the second the turn would keep
wakes nothing (`voice/desk.py`). The second is the clip owner's own, which keeps what the speaker played over each
buffer, so the echo's tail after hands stops is still hands'; the pair is read by the data sources, `imic` and `ispk`,
of the devices the streams opened on (`voice/coreaudio.py`), so headphones in the jack, built in too, are not it. Each
hearing records `over_hands` and `built_in`. The
pause after the wake word is no end of the turn: Smart Turn judges the vocative
complete, so a stop goes to it only once speech has started again after the wake word.
The models are reset at the wake (`Life.reset`): Silero is quiet until sure of speech
again and Smart Turn holds none, so what is asked starts as any speech does, after a
pause or in the same breath, and Smart Turn judges it alone. The desk listens for as
long as it is in wake word mode, so the wake word is in the turn's audio for
Whisper.

**The desk is in one of three listening modes** (`hands.voice.desk`). The phone's
button is there for every call. At the desk, one driver (`hands.voice.deskdriver.drive`)
runs for the whole run, and Right Shift held alone opens a turn in every mode. The
mode says what else does. `off`, a cold start's, keeps the microphone closed between
turns. `wake word` listens for the wake word. `conversation` has speech alone open each turn.
A restart comes back in the mode the run before it was in: the run hands it on as
`--listening-mode`, and the new run's desk is made in it, the start's choice. The desk's
listening is off until the models it hears with are loaded, holding the mode last chosen, by
the start, a tap, a tool or a page, and only then makes the listen move, so the gate hears
the desk listen and the mode's cue plays when the room can be heard. One owner holds
the mode (`hands.voice.listening.ListeningModes`), made before the run so a restart told while
the models load still carries the mode last chosen. Each holder is handed the port it
uses: the driver alone writes it, after each step; the tools and the pages read it and
ask; the run's end reads it.
A triple tap of Right Command toggles `wake word`, and one of Right Shift toggles
`conversation` (`hands.voice.taps`): three presses of the modifier alone inside a second,
with no other key between. Either switches straight from the other. The brain's
`listening_mode` says the mode, and `set_listening_mode` chooses one, as a page's
mode button does, through the same queue the taps step in. Each change of mode plays its own cue. A voice turn open
as the mode changes is sent, and a push-to-talk turn goes on. The desk is one value whose
variants carry the mode, so a push-to-talk turn and a voice turn are never open together, and
the voice opens nothing while push-to-talk is down. Every model the modes hear with, Silero,
Smart Turn, and the wake word's, is fetched and loaded as the desk starts, and one
that cannot be fails the run with what could not be loaded.

**How a voice turn ends is one piece of code, whoever owns the turn.** The rules are
`hands.voice.voiceturn`: a pure step over a turn that is `Waiting` (the wake word opened it
and what is asked has not started) or `Speaking`, and what it is told, which gives the turn
after or how it ended: sent, sent at the limit, or thrown away. The work around Silero and Smart
Turn is `hands.voice.turnlife.Life`: hearing a buffer, judging, and, as the owner's turn moves
from one to the next (`Life.moved`), clearing Smart Turn of a turn that closed and setting the
deadlines of one that opened. The owner of the turn holds which one is open and steps
it in the order things were told: the desk's phase at the Mac, the gate for the phone. `Life`
holds no turn, so each end, verdict, limit and ask names the number its owner minted as the turn
opened, and the owner applies it only to that turn; one for a turn that has since been replaced,
even one opened at the same instant, ends nothing. A verdict that ends a turn is given to its owner first, ahead of whatever was told while Smart Turn thought, by `Life` for every owner alike. The models take one use at a time, and `Life` refuses a use begun beside another.

**A listening desk listens between turns.** The listening modes move the gate with
push-to-talk's own moves, plus two of their own: `listen` as the desk leaves `off` and
`deafen` as it returns. Off, the follow-up window makes the same two, `listen` as it opens and `deafen` once it and what
it opened are over. Both come from one rule in the desk's step, for every move of its phase: the gate is told the desk
hears the room exactly while `hears` says it does, each move named for what it hears for: the mode where that listens,
off the window (`voice/desk.py`). The step also says what closed each window, and why none opened when hands stopped speaking;
`desk.model_reset`, beside it, says when the models are reset in full or only in their speech state, so the driver only
carries out what the desk decides. Hands stopping speaking is the speaker's news: it tells each time hands leaves who is
speaking, with where hands spoke, so a reply played on the phone, or to a desk with no microphone, opens no window
there. For a TTS's audio, Pipecat says hands stopped
only on the stop frame the TTS sends behind a response's last audio, so the window follows a reply played to its end,
not a pause between its sentences. While the desk listens, the gate rests at `listening`
between turns rather than `up`: the microphone's bytes reach Whisper, which keeps the last
second of them as Pipecat keeps audio nobody is speaking in, so the turn the voice opens
starts with the words said while Silero made sure of them (about 0.2 s). Listening is each
place's own: the gate holds the set of places that listen, the desk's listening mode and the phone's
never move each other, and the gate rests at `listening` only where hands is at a place that
listens. At the phone while the desk listens, the gate rests at `up`, what the desk hears opens
no turn there, and the desk listens again once hands is back; the reverse holds for the phone. Both models hear the desk through the echo canceller; measured on MacBook speakers, a
canceller that has heard one reply lets none of the next trip Silero, where the raw
microphone tripped it at every phrase, and only the first two seconds of a fresh
canceller's life let one through.

**The phone is a second place, beside the desk.** The desk is the Mac's own mic and
speakers; the phone is a page hands serves (`hands.voice.phonepage`) that a phone
opens over the LAN or the tailnet, with a talk button. Both are there for the whole
run, with no setting to choose between them: the gate holds the place the last turn
was opened at, and that place is where hands is. The pipeline hears only that place's
microphone, so Whisper gets one stream of frames, and the speaker plays to that place,
so a reply, a session's news, and a turn's tone go where the user is
(`hands.voice.floorcontrol`, `hands.voice.microphone`). A call connecting moves hands to the
phone, unless push-to-talk is pressed or a clip is open at the desk: a page can call
again by itself, so hands stays for them, and the phone's first press takes it there.
The call ending moves hands back to the desk in the same step, sending the phone's
clip, so nothing is played to a phone that has gone. An offer answered but not yet connected moves
nothing, so a page that cannot reach hands never holds its speech; the newest offer
lets go of any older one not yet up, and replaces the call that is up once it
connects. Only the user's hand, by push-to-talk at the desk or the phone, opening a turn
at the other place moves hands, or a call: a voice the desk hears, which can be
anyone's or nobody's, opens turns only where hands is, and a Shift typed at the desk
while the user talks on the phone arms nothing. A hand's move sends the clip open
where hands was, so no turn the user opened is thrown away, and the gate cues and
tells the moves as it took them. Only a turn opening moves hands, never a press still
arming, which may be Shift: so a clip
at the place hands is not at keeps none of the words said before it opened a turn,
and typing at the desk never takes a call's replies off the phone. The phone listens between turns
when its page says so: `mode` is `off` or `wake word`, held for the call and `off` as each call
starts, and the page's `wake` opens a turn only where hands is at the phone and it listens, or is
answered `unopened` with the gate's reason, which the page shows in hands' words (hands is at the desk is no
mistake of the page's, the phone not listening or a turn being open is). Each `wake` is a `phone.wake` event, each change of
listening mode a `phone.mode_changed` event, from and to and what made it, the page's word or a call that came or went,
and each `detector` a `phone.detector` event, its `state` `loaded`, `waiting` (hands gave it no answer, with why),
`answered` (hands did, after a wait) or `failed`. A word the detector heard that opened no turn, for a turn of
the page's own was open or its edge was on the way, is a `phone.ignored` event with its score, so every hearing is in the record; and
each outcome of the page's asks to keep its screen on, or of the browser taking the lock back, is a `phone.screen` event,
`kept` or `unkept` with why. The phone has ears of
its own, a second Silero and Smart Turn loaded before its page is answered (`phone.loaded`), and a
driver (`hands.voice.atphone`) that runs the shared life of a voice turn on the audio of a wake's
turn: it hears from the wake on, never the second the page sent before it, and asks the gate to end
the turn by the same rules as the desk's wake word turn, one `phone.turn` event for each turn
followed: how it ended, by which move (the limit is `timeout`, a wake nothing was asked after `drop`), and what
ended it, a trigger, a call, or the listening mode going off. The brain's `listening_mode` and `set_listening_mode` speak for the place hands is at:
at the phone they say the phone's listening mode and that the page's `Phone wake word` button sets it, and
change neither mode. Each move of hands
between the places is one `place.moved` event: from where to where, what made it (the trigger, or a
call), and whether a clip open at the place it left was sent. A move
a call made is part of that call's trace.

**Cues say what hands is doing while it is silent** (`hands.voice.cues`). A
turn's edges are cued as the gate moves, whether or not anything downstream takes the
turn. Two more cues are for silence: a high rising pair when a turn's words go
to the brain, which a clip that heard nothing or was dropped never reaches,
and one steady tone when hands acts: at each call of one of its tools but `stay_silent`,
and at each burst of progress that is heard, so never another session's, a muted one's,
or any under do not disturb. They are owed into one queue and played once nobody is
speaking, as Pipecat's started and stopped speaking frames say for hands and for the
user, and once the cue's spacing since it last played is up: the working tone sounds at
most every two seconds, the receipt is never held behind it, and what is owed meanwhile
plays as one. Each play is a `Cued` line in the audit log, with how many it stood for,
how long it was held, and where it went, which is nowhere while no speaker is attached.

The call (`hands.voice.phone`) is one WebRTC connection made with aiortc directly.
hands' speech goes to the phone on an audio track. The phone's microphone does not:
the page sends it as plain 16-bit audio over the call's ordered data channel, in
order with its button's presses and releases, and holds a release back until every
block its microphone captured before it has been sent. A release that overtook the
words said before it would cut the end of the turn; on one ordered channel the button
travels with the audio, as `FloorControl` enqueues the gate writes in order with the desk's frames. Earbuds keep
hands' voice out of the phone's microphone, so the phone's audio is gated by its
button alone.

The same channel carries, the other way, what became of each clip. The latency
observer (`hands.voice.latency`) tells the phone each milestone of a turn as it logs it
(`hands.voice.milestone`): each clip opened, `released`, `transcript` or `no words`,
`first LLM token`, `first audio`, and `failed` where a stage failed first. The page
shows the last one under its button, with the time since the button was let go
counting while a reply is waited on, and the time to the first sound once it
comes. Every time shown is the page's own clock, from the button let go to the
milestone arriving, so it is the wait as felt at the phone, the network included.

`no words` is a fact of the turn and not of a clip: the user aggregator says the
turn ended, and no clip it took in had words, so nothing is sent to the model. A
silent clip released after one whose words are in is answered with the rest of its
turn. `failed` is a pipeline error that leaves the release unanswered: one after
the turn was sent, which is its reply failing, or one while the turn was taken in
where the turn then ends with no words, which is Whisper failing on it. Both end
the turn's latency window, so what hands says next, the failure itself included,
is not timed as the answer. `first audio` is the first sound after the release,
whatever hands said with it, and the page says only that hands spoke.

A clip's release names the clip by number, since a hand at the desk can take hands
there and send the phone's clip while its button is still held, which the page then
says. Which clip is the page's is bound on hands' side, never by when a message
arrives: the page and its call each number the presses on the ordered channel, the
call notes the gate's turn each press opened as it arrives, and the clip the clip
owner opens as that turn is told to the page as that press's. The page takes only the
release of the shown press's clip. The milestones after the release are of the turn and carry no
clip, so the page places them by where they fall: each names the milestones it may
come after, and until hands says it took the clip shown, nothing else told is of it. A milestone of a clip the
page has let go of is not shown. A call's `phone.call` event counts the milestones its
page was told.

hands answers every press of the page's exactly once: `opened`, naming the press and
its clip, or `unopened`, naming the press and why, which is a turn that began and ended
between two of the page's messages (a tap shorter than one), so the clip owner never heard it open.
Every clip ends exactly once, as `released` or as `discarded`, naming the clip. The page
says `Heard nothing from that press.` for an unopened press and for a discarded clip, and
the milestones after it are of no clip it shows.

The channel also carries the transcript (`hands.voice.transcript`), which the page
keeps under a button, hidden until asked for. Every message on it is one JSON
object whose `kind` says which it is: a `milestone`, or a line. The user's words are
the line Whisper heard of each clip. Each of hands' sentences is told twice: as the
output transport writes its first audio, and as it lets the sentence's end go, or a
barge-in cuts it off. Its text alone is no start: the first sentence of a reply is
let go before its audio is made. pocket-tts reports no word timings, so hands
measures its speaking rate off each sentence played to its end and tells it with
the next; the page sweeps the highlight through a sentence's words at that rate,
holds on the last word until hands says the sentence is done, and strikes through
the words a barge-in, or the call ending, cut off. The `phone.call` event counts the
lines told beside the milestones.

**The phone's page shows what the brain is doing, and stops its turn** (`hands.voice.brainpage`).
Below the Conversation link, one line says Idle, Thinking, or the call the brain runs, with how long
it has run, and each call it is running now with its input; beside it, one Stop. Nothing on the page
reaches a working session. What the brain is doing is its stage's to say (`BrainStage.work`), from
what it already heard on the wire: the turn in flight, and each call a reply of it made whole that
no request has yet carried a result of. A call's input is read by the wire's one reader
(`hands.core.wire.tool_input`); one that is not a JSON object is shown as unreadable, never as an
input. The Stop posts the turn it was shown, and `BrainStage.stop` stops only that turn, through the
brain's one stop (`Brain.interrupt`, Escape then Ctrl-C with its input held), which ends it as
`BrainStopped`: never said as a failure, and an `AlreadyEnded` for a turn the brain has moved on
from. A turn stopped before any block of its reply ended is gone from the brain's history (Escape
gives the prompt back to the input, and the Ctrl-C empties it), so what it asked is told the brain
with its next turn. Both routes are served beside the phone's page under its token
(`hands.voice.bearerroute`): `GET /brain?seen=<version>` and `POST /brain/stop`. A read that has seen the
work waits until it changes, by the conversation page's loop in `hands.voice.longpoll`, a look being
a digest of what the stage holds in memory. Each read is one `brain.read` event, with what the brain was doing, how many calls
it ran, and the wait's facts; each Stop one `brain.stop`, with the turn it named and what came of it.

**The phone is one app: one document holds the call, and the views are mounted under it**
(`src/hands/voice/app.html`, `app.js`, `call.js`, `views/`; design-docs/phone-sessions/design.md, "The one app"). The
call is `call.js`, loaded once with the document and never mounted or unmounted; the hero (talk button, state line,
count, the wake word's button) is the document's, with a row of views under it: the big round button on the Call view at the
top of its scroll, melting into a bar across the top as that view scrolls (`views/call.js`), and the bar on every other view; `hero.js` is the one writer of its shape. `ROW` in `hands.voice.phonepage` is the one place that says which
views there are: hands draws the row from it into `app.html`, answers each path of an in-app view with the document
(`no-store`), and serves the scripts the app is made of, so `app.js` mounts the module each link names. `app.js` mounts
the view of `location.pathname` as `mount(root, route, signal)`; a tap on a view is `history.pushState` with the phone's token
kept in the fragment, and the back gesture is `popstate`, so neither unloads the document or touches the call. A reload
ends the call (`pagehide`) and comes back at the same view with Connect. A page the row does not yet hold as a view (at
present the conversation and the gallery) is served at its own path and opened in a tab, as before. A view's reads run on its
`signal`: leaving the view aborts it, which ends the read in flight; hands sees the connection close at its next look
(`hands.voice.longpoll.waited`, the one place a read ends with its connection), answers nothing, and records that
`brain.read` with `page_left`; no other read starts. Every other handler runs to its end whether or not the phone is still
there. The Call view's brain panel is drawn into its `root` from a template as it mounts and is gone with it; the
transcript the call writes, and its toggle, are the document's, shown while the view is.

**Every phone page asks hands through one module, `/hands.js`** (`src/hands/voice/hands.js`, served
by `hands.voice.phonepage`), which each page imports: a request whose outcome is hands' answer, its
refusal, no answer and why, or that its asker left; a request asked again for as long as what came
of it may pass (`patiently`); and a read until whoever reads it leaves. Every read is answered
as `hands.voice.longpoll.Read`, `{seen, waits, now, shown}`, built by `waited` alone: the version of
what it shows, how long the page's next read waits at hands, which bounds that read on the page,
the Mac's clock as hands answered, by which the phone's page times the brain's work, and what it
shows. Each outcome that is not an answer says whether asking again may change it (`transient`):
hands' 503, and an answer that never came, may pass; any other refusal, and an answer the page
cannot read, would come again the same. A read that may pass reads again with nothing seen, and
any other ends the page's reading. A read and a request take the signal of whoever makes them, a view's or `PAGE_OPEN`'s, as their first
argument: aborted, a read ends with nothing said and a request's outcome is `left`, neither a failure of hands' nor of the
way to it. `tests/test_handsjs.py` runs the module in QuickJS.

**The conversation page is the log's conversation, with a box to type in**
(`hands.voice.conversationpage`). It is served beside the phone's page, on its port and
addresses, at `/conversation`, and asks for the phone's token the same way (`bearer_only`
in `hands.voice.bearerroute`, over `hands.core.bearer.bears`, the one check of it). It shows the newest 200 moments of
the audit log as `hands recall` folds them (`hands.sessions.recall.Moments`): what the
user said, what hands said, what was sent to a session and answered there, and each
tool hands called (its `tool.run` event), whose arguments and result open on request.
`hands recall` leaves the tool calls out. The daemon keeps one fold of the newest 200,
read on from the log offset it last reached. A page's read says how many changes it has
seen and waits up to 25 s for another, so it is answered once something is said, and a
send seen to fail later, or a session named after it, is redrawn where it was. Words
typed are queued into the voice's pipeline as `Typed`, which no interruption drops, and
Whisper takes them as a clip of their own with the `typed` opener: opened and ended at
once, and heard in line behind the gate's clips still being transcribed. That is not a trigger: it moves no gate and
leaves hands where it is. A typed clip cuts hands off as it opens, as a press does,
and joins a turn a clip of the gate's has open. From there the words reach the model,
and come back to the page through the log, as words said do. Each read is one
`conversation.read` event, with what it had seen, how long it waited, and how many
moments it gave. Each send is one `conversation.typed` event, with how many characters
were typed. A request without the token or with no words is refused, and its event says why.

**The backlog page is a project's lit backlog, ordered by dragging** (`hands.voice.backlogpage`).
It is served beside the conversation page, at `/backlog?project=<directory>`, under the same token.
Every read is `sighted` (`hands.voice.summaries`), the one read of a backlog the `read_backlog`
tool makes too: the backlog lit lists, read fresh, each ticket's summary from the summary store, and, while
any ticket has no summary, the project is asked for to be summarised in the background, once however its path is
spelled. Every route of the pages beside the phone's checks the token in one place
(`hands.voice.bearerroute`). The page draws the backlog's roots in the order lit lists them: lit's roots in rank order, and
a ticket inside an epic lit closed or archived in that epic's place; each over its children, with the summary where one is said and never the description.
lit ranks a ticket only among those inside the same parent (`Backlog.above`: a parent lit keeps,
in the backlog, closed, or archived; one deleted frames nothing), and a rank across parents is not refused by lit: it
ranks the parent instead and exits 0. So a drop is parsed against a fresh read by `Backlog.move`,
which refuses any move outside one frame; it is made with `lit rank --above` or `--below`; and the
read after it must have the ticket directly beside its target, or the answer is a conflict saying
the backlog changed while it was moved, with lit's own words of what it ranked; nothing is undone.
That one read settles the rank whatever lit exited, since lit's reference says of no failure that it
comes before any write, and the drop is answered with it. Only a lit that could not be started is
known to have written nothing, and no read is made after it. A rank whose backlog could not be read
again, or that lit no longer tracks, is said as not known. The page keeps no order of its own: it draws what each
answer carries, one request at a time in the order they were made. A drag holds that queue until it
is dropped, so a read asked for meanwhile never redraws the rows it is placed among, and no drag
begins while a request is under way. Anything that ends the pointer's stream without a release, a
cancel, the capture lost, or the window losing focus, ends the drag dropping nothing. Each read is one `backlog.read` event, with how many tickets it drew and how many of
them had a summary, counted from what the page is given; each drop one `backlog.ranked`, with the
ticket and where it was put, whether the read after has it there, what lit said of it (`ranked_said`), and why it was refused or failed.

Each epic is drawn shut, with how many open tickets it holds, until it is tapped (or, focused, Enter or Space); which
epics are open is the page's own state, kept across every redraw. An epic with no open ticket beneath it is not drawn,
as a finished one is not; the brain's summary still holds it. Every ticket inside an epic has a High, a Normal, and a
Low button (`Level`, the one vocabulary the buttons, the titles, and the parse derive from), but for one whose epic lit
ranks inside anything but the roots or an epic the backlog holds: lit files a ticket only inside an epic, and nothing is
made inside work lit closed or put away. A press moves the ticket with `lit parent set`,
keeping its id, into the epic of its epic's topic for that level: the epic lit lists, emptied or not, the first ranked where
there are more, inside the same parent as the ticket's epic, whose lit topic is that of the ticket's epic and whose title is exactly `<topic> - <level>`, the
topic's hyphens shown as spaces, as in `wake word - high` (`Backlog.level_epics`, the one way it is found; a press never
makes a second epic for a level lit lists in the frame; one whose every ticket is closed is finished work, and one lit
archived is put away, and lit lists neither, so a press makes another epic for the level). lit holds which epic is which level, in its title and topic, read fresh; hands
keeps none of it, and lit's own priority is not touched. Where there is none, `lit new --type epic` makes it in that
parent, the backlog is read again to find it by its title and topic, and it is ranked through `Backlog.move` so the
topic's levels stay high over normal over low: directly above the first of its epics for a lower level, else directly
below the last for a higher one, else above the ticket's epic for high and below it otherwise. The epics are then
ordered by dragging, and `lit next` follows their rank. An epic made whose rank lit refuses, or that cannot be ranked as
asked, is left at the bottom of its frame and the ticket is not moved; a later press finds and uses it as it stands. lit
keeps a moved ticket's rank, so once moved it is ranked below the last other open ticket of its new epic, through
`Backlog.move`, unless it is last among them already. `Backlog.leveling` is the one check: a ticket at the level already, a closed one, or one with no level
(`Backlog.standing`), is refused before lit writes anything. Every drop and press in a project runs alone, from the read
it is checked against to the read that shows it, so two pages never both make one level's epic. Each of a press's writes
is settled by the one read after it, as a drop's rank is, and the press goes on from that read: the epic made, found by
its title and topic; the epic where it was ranked; the ticket in the epic; and the ticket last among the epic's open
tickets. A write that read does not have is a conflict. While no lit has run for a request, its answer opens with what was
not done ("not moved", "not leveled", "not noted"); once one has, it says what the read after shows, since lit may have
written. Each press is one `backlog.leveled` event, with the ticket, the level, the epic it went
into, and whether the read after each write has the epic made, the epic ranked, the ticket in it, and the ticket last
there, each "yes", "no", "unknown" from when lit is asked until the read after settles it (and where it could not be
read, or the request was cancelled meanwhile), or "unneeded" where the backlog had it already, each beside what lit said
of it (`<fact>_said`), and why it was refused or failed. A step the press never reached is not on its event. A level epic carries its topic, so a ticket in `wake word - high` pressed Low goes to `wake
word - low`.
A press shows on its card at once and nothing is redrawn, so the next card is where it was and a person goes down the
list pressing: nothing on the page moves on a press, a note's save, or either's answer, and what went wrong is said over
the card, out of its flow. The requests go to hands in the order pressed, and a leveling that holds is answered 204 with
nothing more, its check made on `read_backlog`. The header, one line of fixed height, says how many presses are still
sending, and leaving the page while any are is asked about first. Once the last press for a card has ended, a failed one
puts the card at the level lit holds for the ticket, read again, since lit may have moved it before the failure; a press
made on it meanwhile is left alone, and until lit is read after a card's last press, any redraw draws that press. Once a
press has moved a ticket the tree is out of date: the header offers Reload, and a drag on the old tree is refused. Each
card also carries a note field: a note saved there is `lit comment add` on the ticket, for whoever changes the ticket
next, taking its turn among the project's writes, since lit refuses a second writer. Drafts, saves under way, the last
note kept, and what last went wrong are the page's state by ticket, so a redraw keeps them, and the field keeps its
height while it empties, says the note, or takes back one lit did not keep. Every write from the page is signed by the
person hands runs as: a `Person` is the name lit is given with `--by` and the environment hands was started in without
`CLAUDE_CODE_SESSION_ID`, which lit would sign with instead; every command run for them runs in it, a `lit rank`, which
takes no `--by`, too. `hands file-tickets` writes as `Inherited`, signed by the session it is run from. Each note is one
`backlog.noted` event, with the ticket, its length, and whether the read after has it: a note on a ticket lit does not keep is
refused before anything is written, and one is kept where the read after holds one more comment with its words by the
page's signer than the read before.

A browser gives a page the microphone only over HTTPS. Under the tailnet name,
hands shows the certificate `tailscale cert` issues for it, which the phone trusts
as it is; under a LAN address it shows a self-signed one, which the phone is asked
once to accept, and which hands makes again at a start within 30 days of its end;
the tailnet's is asked of Tailscale again while the page is served. Serving it is one
`phone.served` event, and each daily ask of Tailscale after it one `phone.renewed` event,
the root of a trace of its own; `phone.served` follows the pipeline's start, so it is no
part of `hands.start`. A certificate Tailscale issues, once it has loaded, is the one served
under the tailnet name from then on. Each event names the tailnet name served and when its
certificate ends, and when Tailscale is asked again; one Tailscale refused, or whose
certificate would not load, fails in Tailscale's words or the certificate's and keeps the
one served. While a certificate is served, Tailscale is asked again daily; while none is, as
at a login where Tailscale is still starting, it is asked again a minute on, the wait
with exponential backoff on each refusal, up to a day. The page is open to anyone who reaches the port; a call is not: an
offer must carry the phone's token, a secret in the home that travels in the page
address's fragment, which a browser never sends with the page request. `hands phone`
prints the addresses with the token, the first as a QR code. aiortc never notices a
browser closed outright, so a page that sends nothing for `IDLE_TIMEOUT_SECONDS` is hung up:
it sends a message every 20 ms for as long as it is open. Those messages are the pipeline's clock, each one a frame, and
what is in one depends on whether a turn is open: inside a turn, the microphone as 16-bit audio; outside one, a `silence`,
`{"kind": "silence", "samples": N}`, which counts the samples the page held back and carries none of them, and which `Phone`
hears as that much silence at the call's rate, through the path audio takes. No microphone sample leaves the phone outside
a turn: a press and a release each wait for the tap's mark to come back, which ends the message being gathered, so what
was gathered before a press goes as a count and what was gathered before a release goes as audio, ahead of `release`. A
message that hands cannot read (audio or a count of more than 100 ms, which is five of the page's messages, a count of
no samples, audio that is not whole samples, anything else) is rejected, logged, and counted on the call's event, and does
not count as the page being alive: a page that sends only those is hung up as one that sends nothing. The page does the same the
other way: hands sends its voice every 20 ms, silence and all, so a page that has received
none for 3 s, or whose channel closes or connection fails, takes its call as dropped and
calls again on its own, after 1 s, then with exponential backoff to every 8 s, at once when the page is
brought back to the front. A press whose call never opens is said and not made again: the
user is there to press once more. It keeps the microphone open between calls, because a
browser opens one for a press, not for a page calling on its own, and ends when the
microphone is taken away, since no call over it would be heard. Every offer names
the page, by a name it makes itself as it opens, and what it asks: a press of Connect
`take`s the phone from any page, and a page calling again `resume`s it, which hands
declines with a 409 while another page has the call or an offer in. Then that page
keeps the phone and this one stops calling until Connect is pressed. So two pages left
open never take the phone back and forth, and a page whose old call hands has not yet
hung up replaces it. Each call is one
`phone.call` event, the root of a trace of its own, from its offer to its end, written
as it ends: refused at the page, for no token or no offer; declined, as a resume; let go
before it connected; or left after hands was at it, with how long after its offer it
arrived; and why. Each one read names the page and what it asked (`asked`). One whose
body could not be read, or that hands could not answer, is failed with what raised.

**One audio owner.** Pipecat's output transport is the only thing that plays sound.
When two sessions finish at once, their utterances line up behind it instead of
overlapping.

## Loud failure

In an audio system the default output is silence, and silence is what "thinking"
sounds like too. So every failure has a path to the user that does not depend on the
thing that failed `[LAW:no-silent-failure]`:

1. **Speech.** The system channel says "the language model is unreachable", "speech
   recognition failed for that turn", "the session cc-hands is gone". These need
   no model. `hands.voice.system` renders each fact from a
   template and queues it at the TTS processor, past the LLM and out of the replies
   the audit log records, so no system line reads as a reply the model gave. The worker's
   `on_pipeline_error` routes every error by the processor that raised it: the LLM's
   become "unreachable", "usage limit reached, until <when it lifts>" (read from the
   API's message, never spoken from it), or "failed: <category>", Whisper's become "speech recognition failed for that turn",
   and a TTS error goes to the screen. Pipecat files an SDK connection error
   under UNKNOWN, so "unreachable" is recognised from the exception type. A model reply
   with no words and no call in it is the model's failure too, "sent back nothing": the
   API services read it off the frames they push (`EmptyReplyFails`), excusing the reply to a call's result, and
   the brain's stage off the wire across all of a turn's replies; a turn the model ends with stay_silent made a call,
   so if it did nothing else it stays silent, and a reply cancelled mid-stream was abandoned, not empty. A turn that acted and closes on nothing,
   by an empty reply or by the second stay_silent after it was sent on to say what it did, is said as "the language model
   did not say how that went" (`ModelActedUntold`), because "sent back nothing" would tell the user nothing happened. A user's
   turn with no request of its own heard, not joined to a turn Claude Code opened and not spoken over, is said as "the language
   model gave no answer to that turn" (`ModelUnanswered`), since the stage cannot tell a request that was never sent from one
   sent for another turn. An Anthropic request that times out, which Pipecat
   drops with only an event, is said as unreachable. A turn Whisper
   transcribed to nothing asks nothing, so it is not said, only logged, and neither is a
   muted microphone, whose every turn comes back empty. The `Whisper` subclass resolves the clip as the transcription ends, so the
   turn closes then rather than after the user turn's 5-second stop timeout. The
   channel says a burst once: a fault is not said again until ten seconds have passed
   since it last was. A fault that recurs recurs in bursts, and on 2026-09-22 push-to-talk held
   down queued hundreds of empty turns whose reports then went out every 0.43 s for as
   long as they drained — which is not a loud failure but a
   jammed one, because nothing else could have been heard while it ran. What ends a
   burst is a span of silence and not some other announcement, because in the case this
   exists for there is never another one: with no microphone, staying quiet
   until something else was said would leave a user pressing push-to-talk at a daemon that
   has gone permanently silent. What a burst costs is the saying and never the
   knowing — every occurrence is still a log line. `Announced` is written where the
   sentence was taken, handed to a working TTS or accepted by the screen, so a
   notification the screen refused is a logged failure rather than an announcement.
   How often hands tries and what the user was given are two facts and are kept
   apart: the window is taken when the channel decides to speak and not after it has,
   because Pipecat dispatches each pipeline error on its own task, so a dead TTS
   raising once per queued frame puts hundreds of those decisions in flight together.
   The window is taken on the fault and never on the sentence: Pipecat's text for a
   silent utterance carries a fresh context id every time, so `Post` holds that text
   as what varies and the fault it reports as what recurs, and only a closed set — a
   `SystemFact`'s own sentence, or that fault — is ever a key. The LLM clients do not
   retry: against inferno, the SDK's two retries stretched a refused connection into
   4.6 s of silence. Measured against a refused port on inferno, the failure is heard
   1.75 s after push-to-talk is released. The pipeline's start is spoken too: "hands is up",
   or "hands is back after a crash" when the last heartbeat names a pid that is gone
   without having said `stopped`.
   A run that goes `watchdog.HUNG` (a minute) without a heartbeat ends itself: a `faulthandler` watchdog timer
   is armed as the run begins and kicked by every beat, and its C thread fires where no Python thread or signal
   handler can, a worker holding the GIL included; it writes every thread's traceback to `~/.hands/hang.txt` and
   exits 1, so a supervisor can start hands again. The next run logs the file as an error before anything else
   it does, so a run that hangs in turn still leaves the hang before it on the log, and empties it for its own.
2. **Screen.** The daemon writes `~/.hands/status.json` every heartbeat with its pid,
   uptime, pipeline state, last audio out, the count of live sessions, whether a turn is
   open, and each way it is running degraded (the microphone is open on no device; the
   collector has not taken all of a signal's last few batches), each in its own words, and the Python environment it runs from, the one a restart starts it on again, which `hands update` checks against the one it brings current: the uv tool environment, or the checkout's own `.venv` the update was run from. `hands status` prints it, saying every degradation. The
   daemon running is its one writer: a run locks `~/.hands/hands.lock` before it reads the
   heartbeat or listens, so a second `hands run` on a home a daemon holds is refused there,
   says that hands is already running and the pid the lock names, and leaves the heartbeat
   and the sockets alone. Every run asks the lock as a unit of work of its own, `hands.hold`, whose `holder` fact names the daemon holding the home, or none where this run took it, and whose `retries` count the asks where the holder let go between the lock refusing and naming it; a refused run writes only that, ok and at info, since hands running is no fault, and makes no start. A restart's run refused is the one fault there: it is the process that held the home, so it lost the lock, and hands ends with it; its `hands.hold` fails, at error. When TTS itself is down, a macOS notification is posted through
   `osascript`. `hands indicator` is a menu-bar status item in a process of its own,
   which `hands run` starts in a session of its own, so neither the daemon dying nor the
   terminal's Ctrl-C takes it down first. It lives while the process that started it does,
   and once that is gone, until the light leaves up: it posts that notice and exits. A
   restart keeps the process, and the run after it ends the indicator the run before showed
   (SIGTERM to its process group, which it ends on as it would by itself, then SIGKILL to the
   group if it has not within a second) and starts its own, on the code it runs. Once a second it judges the heartbeat through `heartbeat.look`, the one
   read-and-judge that `hands status` and the crash check at start also use. Its title
   shows one of six lights: up, not
   responding, down, refused (a start that ended before it ran, with its reason), off (stopped or never ran), and unreadable. An unreadable heartbeat
   is warned of as loudly as a dead daemon. Up with any degradation is still the up light, its title
   a warning naming every degradation, and a turn open beside it; a daemon with no microphone never says a turn is open. It posts a notification when the light
   turns to a light other than up that it was not showing (stuck turning down, as a hung run's watchdog ends it, included), or a degradation the look before did not show arrives, at most once a minute, so a loop that
   stalls and recovers over and over is not announced every time. A departure inside that
   minute is held, and posted when the minute is up if what it held still holds: hands still not up, or the degradation still there. A daemon it finds already
   down on its first look is shown but not announced. A heartbeat whose pid is outside
   macOS's `1..99999` does not parse, since no process can have it. A pid counts as the
   daemon only while the process holding it started no later than the heartbeat's
   `started_at`, with a second of slack for a clock stepped back. The start comes from
   the kernel (the `kern.proc.pid` sysctl that `ps` itself reads, about 10 µs), and it
   is the rule the session sweep uses, from `hands.sessions.processes`. A pid that a
   later process took, after a crash or a reboot, reads as down rather than as not
   responding. `hands tmux-status` draws the same title for a tmux status line, styled by the
   light (`indicator.segment`): green up, yellow not responding or degraded, red down, refused,
   or unreadable, grey off. tmux runs it every `status-interval`, and it exits 0 whatever the
   verdict, since tmux shows what is printed.
3. **Log.** Every effect and every failure is one line in the segmented log
   `~/.hands/audit/`, written by the daemon and by each `hands` command, under one lock
   (`hands.sessions.audit`). Each
   segment is named by its base offset; a line that would take the active segment past
   32 MiB rolls the log to a new segment, which opens with a `Rolled` line, and
   retention deletes all but the segment just closed and the new one. A segment is never
   renamed and, once a later one exists, never appended to, so `hands log` prints the
   newest lines and follows the log across a roll without losing one. Each line is a value encoded one way: its type
   under `"type"`, its fields beside it, nested events and effects alike, and the
   wall-clock time under `"at"`. `Sessions` is the single writer for the session
   side: one `applied` wide event for each event or voice answer the registry applies
   (only one that changed the registry or called for an effect, so a quiet tick is not
   a line), open until its effects are performed, carrying what was applied, each
   effect as a `Performed` with its outcome and time (`Audit` records such as
   `Unregistered` among them), and the effects counted by kind; applied inside a hook
   post, it is that post's child, and a unit an effect opens is its own. One wrapper makes every tool call a
   `tool.run` wide event with its arguments and the result the model was handed, and,
   called in a voice turn, the child of that turn's `tool.call` span; the conversation's
   aggregators write each user turn as `Transcribed` and each reply as `Replied`
   (a line hands says as written and counts as a reply is a `Replied` of its own
   once it is said, and part of the model's where it is said inside the model's turn,
   which runs through its calls to the reply that answers them:
   `hands.voice.conversation.AssistantTurns`);
   the system channel writes `Announced` with whether it spoke or posted; each thing a
   session gives hands to say unasked is an `utterance` wide event, from heard to its fate; and a
   loguru sink turns every warning and error the terminal shows into a `Logged` line at its level, so the terminal's
   warnings and errors are the log's (`audit.logged_to`, set up with the terminal by `cli.logging_to` for every hands
   process, the terminal first, so what opening the log warns of is shown). `hands file-tickets <epic>`
   (`hands.sessions.grouping`, `hands.sessions.filing`) groups the log's warning and error lines by cause, a failed unit
   of work whose failure was a unit's inside it counted as `retold` and grouped as that unit, and files a ticket for
   each group no open ticket has, keeping where each group was
   last told on its tickets, as their `Last seen` line, so it files nothing twice. A dictation is
   traced from the words to the readback: `Transcribed`, then the `tool.run` of
   `stage_draft` with what hands said back, which no model rewords. The log watches
   and never steers: a line the disk will not take is lost with a warning on stderr,
   a value it cannot encode is a `Logged` error instead, and the draft, the question, or the tick it described goes on. `hands log` follows
   the file by inode and offset, so a log moved aside is read from its first line.

The daemon runs in the foreground of a terminal, so a crash is seen there, as down by
`hands status`, and as a notice from the indicator. Nothing restarts it: running it
again is `hands run`, which reads on through the spool and speaks that it is back. A
session never hears of hands' state: its hooks spool and return, so a daemon that died,
hung, or was stopped costs it nothing, and what it missed is read when it runs again. Two clocks are never allowed to
disagree about whether the daemon is up: the heartbeat file is written by the daemon
alone, and everything else reads it.

The heartbeat is honest at both ends of a run. `hands run` writes its first heartbeat,
`pipeline starting`, before it imports Pipecat. The models load off the event loop,
which keeps beating, so a new run shows its pid within half a second of starting,
and only a loop that is actually stuck reads as not responding. A SIGTERM,
Ctrl-C, the terminal closing, the restart signal, the `q` key, an edit to the settings, a failed
background task, the pipeline ending on its own, and whatever raises out of the run are each told,
as a cause, to one `Stop` (`hands.daemon.starting`). Its handlers are in place before the models
load, so a stop during the load does not wait for them.
Shutdown lets every permission hook still waiting go undecided, including one that
arrives as shutdown begins, so that session's own dialog stands and the daemon exits
in under a second. After the socket is released, a stop writes a last heartbeat that
says `stopped`, and a stopped daemon reads as stopped even if its pid is later reused.
A crash writes nothing more, so its last heartbeat names a pid that is gone, and it
reads as down. A run with any failing cause counts as a crash, whatever stopped it first: it raises
every failing cause's error together as one group, exits nonzero, is not restarted, and reads as down
until it is run again. Otherwise the first cause says whether it quits or restarts. Each run is one
`hands.run` event, emitted as it ends: `stopped_by` names every cause in the order told, `ending`
says failed, quit, or restart, and a failed run carries its errors. A run killed outright writes no
event, and that absence is the only one the log has.

A start is one `hands.start` event (`hands.daemon.starting.Start`), timed from the moment
`hands run` held its home to the moment the pipeline reported started, so its duration is how
long hands took to be ready. It says which run it is (`pid`, `restarted`, `after_crash`, and on a restart what became
of the `previous_indicator`: ended, killed, exited on its own, or reaped already),
which settings won (the file, the collector, the backend, server,
model, and account, the voice), and what the run listens on (the hook socket, the proxy
and its upstream, the tap, the display route), each added as the step that learns it is
taken, so a start that ended first says how far it got; the display's is the address it
was bound on. It says how big hands was as it ended (`footprint_mb`); the models that load after
it say theirs on their own loads' events. No one body runs a start, so its event is emitted as it ends (`wide.ended`)
rather than held open as a unit over the run: held open, every server and task the start
makes would be inside it, and every unit they ran part of the start's trace. A start told
to stop first is cancelled. A start that cannot be made is failed, with the reason, and
says why on its terminal too; one that anything else ends first is failed with what raised. Refused at
the door (the event tap's grant, `config.toml`), a run holds no heartbeat yet and writes
none, so the one there, a running hands' or a crash's, stands; a restart's run holds the
heartbeat from the outset, its predecessor having beat starting under the same pid.
Refused once it holds the heartbeat (the brain's login, the voice, the brain's start), its last
heartbeat says `refused` with the reason, which `hands status` and the indicator show,
and which the next start reads as no crash.

## Wide events

A unit of work runs inside `hands.sessions.wide.unit`, which leaves exactly one
`WideEvent` however the run ends: ok, failed with what it raised and the frames it
came up through, or cancelled `[LAW:nothing-unseen]`. Code inside the run calls
`annotate` to add a fact and `count` to add to a count the unit declared. It never
emits anything itself. A run that fails without raising calls `fail`, and its event
ends failed with that error. A part of the run that was timed where it happened, such
as a request another process made, is emitted with `child` as its own event under the
unit. A declared count the run never added to is written as 0, so a
run that did nothing reads differently from a run that never happened. A unit opened
inside another shares its `trace_id`. A task that outlives the unit it was started in
cannot add to the event once it is emitted: it is refused with a `LookupError`.

The event leaves through the `emit` the unit was opened with, which in the daemon is
the audit log's `record`. The audit log is the one export edge, and an event is one
more line in it. So a run's facts go on its event and never on a hand-built line beside
it. When a unit of work that already writes such a line is moved onto the floor, that
line type is deleted, as `DeltaRead` was. Each event carries its own `span_id`, and a
unit opened inside another names that one's as its `parent_id`, so a run's units are one
trace.

With `[telemetry] collector` set, the export edge also sends each event to that
OpenTelemetry collector over OTLP/HTTP, carrying `service.name=hands`
(`hands.sessions.otlp`), twice over: as a span, for the trace store, and as a log record
whose body is the event's name and which carries the span's ids, for the event store, so
an event's row opens its trace. The event is written to the log first, whatever becomes of the
collector, because hands reads the log back (`catch_up`, `hands log`): what it holds never
depends on the network. Events are sent in batches, as each signal from a thread of its
own, so a slow or absent collector costs a unit of work nothing and holds up neither signal
behind the other. Each batch sent as each signal is an `Exported` line naming the signal,
each event by its span id, how long the send took, where the collector did not take it,
why, and where it took it with a warning, the warning `[LAW:nothing-unseen]`; a stop waits
on the batches still queued for one timeout in all, and records those it leaves unsent.
Those lines are folded, per signal, into how many batches in a row the collector has not
taken all of (`otlp.failing`); from the third on, every heartbeat hands beats while up,
starting included, carries it as a degradation naming the signal and since when (why each
batch was not taken is its own line, so a failure reworded is not news again), until a
batch is taken or the collector is unset. The `hands.start` event names the collector. Only
`hands run` sends to it. Every other command but `hands tmux-status`, a look at the heartbeat
that tmux repeats every `status-interval` and that would bury the log in copies of it, is one
`hands.command` event, written by the dispatcher those commands pass through (`hands.daemon.cli.commanded`), carrying the command,
the home it ran on, its arguments as parsed, its exit code, and how long it took; it ends failed where the command
exits nonzero, its error the code and the reason the command gave (`exited 1: hands has not run: ...`): each command
returns a `hands.daemon.exits.Exit`, whose nonzero arm carries that reason, so no command can exit nonzero without one.
The unit of work the command ran, such as `memory.recall`, is in its trace.
Those events are in the log alone: `hands status` must answer whatever the config says, so no
command waits on a collector or reads a config.toml to find one. hands names only the collector; which stores sit behind it is
the homelab's.

`hands run` samples its own memory once a minute (`hands.voice.memory`): one `memory.sampled`
event with the footprint and MLX's split of the GPU memory it holds, live and cached, in the
log and at the collector as every event is. MLX's cache of freed buffers is bounded at 1 GB
for every model `hands run` loads: unbounded, it grew to 11 GB over the streaming pair alone
and took the daemon from 6.4 GB to 19 GB in eleven minutes.

## Endurance

The brain talks with the user for hours, and its own context is the one thing in
the system that grows. hands keeps no copy of the conversation beside it: Pipecat's aggregators
are built for a model service that re-reads a whole message list every turn, and the brain is
none, so the list they write to keeps nothing (`hands.voice.conversation.Unkept`) and the
brain's stage is handed only the words of each turn as it ends (`UserWords`). The brain's
context is bounded by its history kept small on the way out and by its compaction
(`hands.brain.context`, above). And because every narration, every tool
call, and every user transcript is also a line in the audit log, nothing that was
evicted is lost: `catch_up(minutes)` replays what was said while the user was away, and
the brain recalls the rest with its own Bash and its `hands:recall` skill, running
`hands recall WORDS...` (`hands.sessions.recall`). That prints, one line each, what the user
said, what hands said, what was typed into a session, and how a session's permission was
answered, keeping the newest that hold every word; hands adds no tool for it. Each recall
is a `memory.recall` event on the log, with how many lines it read and moments it matched. The log is the long memory; the context
window is the working memory; the same pull-not-push rule that governs session
transcripts governs the brain's own past.

## Configuration: one file, parsed once

`config.toml` in the home (`~/.hands`, or `HANDS_HOME`) is read once, by `hands run` before
its first heartbeat, and parsed into a frozen `Config` (`hands.daemon.config`). An edit is taken up the way
everything else on disk is, by the run starting again on it: the watch weighs the
file against the bytes the start read, and an edit that parses ends the run as the
restart signal does `[LAW:single-enforcer]`, said as `SettingsEdited` before the
next `hands.start`, which says it was `restarted`. One that does not parse, or one the
start's preflight refuses (`hands.daemon.preflight`: every refusal a start makes on the home's
files and on a `HANDS_*` setting in the environment it runs in, starting no Claude Code), is said as a
`SettingsEdited` that was refused, and the run keeps what it has. Either is weighed again at each poll while its bytes
stand, so a home-refused edit is taken once the home is mended; it is said again whenever what
refuses it changes. A start that passes the preflight is run with what it read: the brain's pinned claude and
the permission mode its settings name (`core.session.Runnable`), which the launch never reads again.
The login is the one refusal the preflight leaves out: only a Claude Code can say it, so the start
asks it and a weigh never does. A start refused on the home's other files still asks it, beside
them, wherever the brain's own config directory runs a Claude Code. Until promptctl-phone-app-9d9y.h4s reads it from the brain's own API
answers, an edit or a choice by voice made on a brain logged out since its start is taken, and the
restart on it is refused. It is in the home, beside
everything else one hands keeps, so a second home is a second hands with settings of
its own. A file left out, or a key, is the default; a key misspelled, or one its
variant has no use for, stops the start naming it. hands holds no secret: the brain's
login is in its own config directory. The spike's `HANDS_LLM*` and `HANDS_WHISPER_MODEL` variables are deleted, so there
is one source `[LAW:one-source-of-truth]`. `HANDS_HOME` is not a setting: it says where
the settings are, and it is the one thing a hook, run by Claude Code with no arguments
of hands', can be told.

The settings cap `[LAW:no-mode-explosion]`: each config field names a variant or a
number. There are no boolean feature flags. A field that would be a flag is either a
variant with a real alternative or it does not exist. The fields:

| key | what it names |
|---|---|
| `[llm] backend` | `claude`, the brain: the default, and the one harness hands drives so far; a model API called with a key is never one |
| `[llm] model` | the model, one of those hands offers (`OfferedModel`, hands.voice.offeredmodels) |
| `[telemetry] collector` | the OpenTelemetry collector's OTLP/HTTP address each wide event is also sent to |
| `[talk] personality` | how hands comes across, in the user's words: a section of the conversational model's instruction, last before its closing words, so it sets tone and never what hands does |
| `[talk] wake_word` | what the `wake word` trigger listens for: with `wake_word_model`, the phrase the user's model was trained on; with neither, Hey Hands, whose model ships in the package |
| `[talk] wake_word_model` | the full path of an ONNX model the user trained with openWakeWord, given with `wake_word`; checked as the trigger is switched to, as openWakeWord's feature models are fetched then |
| `[audio] input_device` | the microphone the desk hears on: `auto`, the default, follows the system's default; a device's name, as the system gives it, keeps to that device whatever the default is, on the default while it is missing; `off` opens none, and a push-to-talk press says so |
| `[audio] output_device` | the speaker the desk plays on, chosen the same way; `off` plays nothing at the desk (`NoOutput`), and the phone still plays |

The voice is not a setting: the user chooses it by voice while hands runs, and it is
kept in the home's `voice` file. The model is a setting the user may also choose by
voice. hands has no session id, so a choice aimed at hands itself is a tool of its own
(`use_model`), never `send_command` aimed at a session. The choice is an edit to
`config.toml` (`OwnModel`): `[llm] model` is set and every other line stays as written.
It is weighed by the same preflight before it is written, so a refusal is said
while the user is there, and it is written only once the user has heard hands say it is
switching (`Player.heard`). The run then starts again on it as on any edit. `hands run
--model` names a model that outranks the file's for that run and every restart of it (each
re-exec passes the flag again). It is applied where the file is parsed, through the same
offered-model check, and the watch weighs edits on it, so an edit to the file's model alone is
no edit while it holds; a choice by voice is refused naming the flag. The permission timeout is declared in the hook
config, which `hooks.json` is generated from.

## Stack

Pipecat ships every piece the pipeline needs: an in-process pocket-tts service, a
local audio transport over PyAudio, the SmallWebRTC transport, the Silero VAD, and `TTSSpeakFrame` for the system channel.
Verified against the installed Pipecat 1.10 on 2026-09-12. The model's stage is hands' own,
the brain's (`brain/stage.py`), not one of Pipecat's LLM services.

pocket-tts is MIT, 100M parameters, CPU-only by design, reports no word timings, and
streams: measured on this
Mac, first audio 87 ms after the text arrives and about 5.6x real time. Whisper is
large-v3-turbo on MLX, in hands' own process (`hands.voice.transcription`), loaded as the
pipeline is built (the `whisper.loaded` event): the transcript lands about 0.3 s after
push-to-talk is released. LowTalker (~/code/low-talker) serves the same weights from the Neural
Engine, and took 0.6 to 0.7 s for the same clips, by upload and by its Realtime socket
alike (2026-10-04, hands-dictation-2bs.kpm), so hands keeps its own. The words of a clip
still open come from NVIDIA's Nemotron Speech Streaming on MLX (`hands.voice.streaming`), at
its 160 ms streaming mode (one frame of look-ahead), paired with Nemotron 3 Diarization at its
0.32 s preset, which decides each word's speaker before the word is decoded: on this Mac a
clip's first words are out 0.17 to 0.4 s after they are said, and the pair hears 20 ms of a clip
in about 8 ms. It is fetched and loads on a line of its own (the `streaming.loaded` event), so
only its own clips wait on it. Every model's load, pocket-tts's (`tts.loaded`) and a trigger's models' included, is a unit
of work of its own (`hands.voice.loads`) that says the process's physical footprint as it ended
(`footprint_mb`, as Activity Monitor's Memory column shows it: the resident set size `ps -o rss`
gives leaves out what only the GPU wrote, most of an MLX model) and how much the process grew across it
(`process_grew_mb`): the model's own cost where the load ran alone, which the events' times
show, and the last load's footprint is the process with every model it then holds loaded. The
model is the brain: Claude Code of hands' own, through hands' proxy. Measured on 2026-09-12, full
voice-to-voice with Qwen3-30B-A3B on inferno, since retired: a turn with a tool call had
first audio 4.3 s after push-to-talk was released; a plain turn 1.4 s.

Python, `uv`, pyrefly strict. State types are discriminated unions: frozen dataclasses
with a `Literal` kind or a union of frozen dataclasses.
