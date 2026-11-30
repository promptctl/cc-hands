# Barge-in

A barge-in is the user speaking while the brain's turn is in flight: a reply being read, a call
running in silence, a permission question half-said. This document is that flow as a decision tree
and the two decision tables behind it, six scenarios each drawn as a sequence diagram, a rubric of
five criteria, and the run that scores a build against them and turns each failed cell into a
ticket. It is re-checked on every change to the flow. Hands' own words for the flow are mapped to
the standard voice-interface terms first, so an engineer or designer new to hands can read the tree
and the scenarios before the code. The diagrams are Mermaid, which GitHub renders in place: a
flowchart for the tree, UML sequence diagrams for the scenarios.

## The goal

The user can say a short correction, or add a piece of information, without derailing the discussion or
breaking the brain's ability to answer coherently. Pressing Escape, the way before hands, stopped the
agent and took what it was doing out of its memory, so it forgot what it had been asked.

So nothing cut off is thrown away out of hand: what the user did not hear is kept for the brain, and on
its next turn the brain decides whether to drop it as no longer relevant, fold it into what it says
next, or bring it up. Something interrupted that disappeared without the brain's say would leave gaps
in what it knows that it cannot see, and its answers would stop making sense.

## In standard terms

Hands' words for the flow are below, each beside its standard voice-interface term. The interruption rule is
the barge-in rule of [VoiceXML 2.0](https://www.w3.org/TR/voicexml20/), the W3C standard for voice
dialogs, whose `<prompt>` carries `bargein` and `bargeintype`.

| Here | In standard terms |
|---|---|
| the clip | the listening window: the time the microphone is the user's, opened by push-to-talk, a wake word, or conversation mode (open mic) |
| the trigger that opened the clip | the activation mode: push-to-talk or the phone's button, the wake word, conversation mode |
| an interruption | the user starting to speak, which stops what the system is saying: Pipecat's `InterruptionFrame`, and a barge-in (VoiceXML `bargein="true"`) when it stops the brain's turn |
| a clip the hand opened barges in as it opens | VoiceXML's DTMF barge-in: a key press stops the prompt at once, with nothing to recognize |
| a clip the voice opened, the wake word's or conversation mode's, barges in once words are heard in it | nearest VoiceXML `bargeintype="speech"`, which stops the prompt on detected speech; the echo canceller takes hands' own voice out of the microphone's sound before anything hears it, so speech left in it is a person's, and a cough or a door, which the recognizer decodes to no words, cuts nothing off |
| the brain's turn | a dialog turn: one message to the agent and everything it says and does in reply |
| a session telling | a proactive notification: hands speaking about a Claude Code session unprompted |
| the note | context carry-over: what the next turn is told about the one cut off |
| `resume`, `skip`, `repeat` | playback controls over what was cut off |

## The decision tree

Diamonds decide; rounded boxes end a path and name the scenario below that exercises it. The two
tables under the tree carry the reason for each branch and the code and test that hold it.

```mermaid
flowchart TD
    speak(["The user speaks"]) --> opened{"What opened the listening window?"}
    opened -- "push-to-talk, the phone's button" --> now["Barges in as the window opens"]
    opened -- "wake word, conversation mode" --> whisper{"Are words heard in it, after the canceller took hands' voice out?"}
    whisper -- "yes" --> words["Barges in once they are"]
    whisper -- "no: nobody spoke, a cough, the room" --> nobargein(["No barge-in: the reply plays on as if nothing had opened"])
    now --> inflight{"Is a brain turn in flight?"}
    words --> inflight
    inflight -- "no" --> nextturn(["Not a barge-in: the words are the next turn"])
    inflight -- "yes" --> again{"Was it already stopped?"}
    again -- "yes" --> once(["Nothing more: once is enough"])
    again -- "no" --> left{"Is anything the brain said or asked still to be heard?"}
    left -- "no" --> queue(["Not a barge-in: the turn goes on, the words queue as the next turn, and hands answers them at once (S2, S6)"])
    left -- "yes" --> heard{"Is the user answering a permission question they heard to its end?"}
    heard -- "yes" --> answer(["Not a barge-in: the words answer it (S4)"])
    heard -- "no" --> barge[["Barge-in (S1, S2, S3, S5)"]]
    barge --> fates["Speech stops at once, and what was not spoken goes into the note (each thing cut off and its fate: the table below the two decisions)"]
    fates --> note(["The next turn: the user's words, then the note"])
```

## Two decisions

**1. The interruption.** The trigger that opened the clip decides when the turn interrupts hands (`voice/turnstart.py:1–15`;
the mechanism, `docs/architecture.md:1683–1707`). The interruption is Pipecat's `InterruptionFrame`.

| The clip was opened by | It interrupts |
|---|---|
| the user's hand: push-to-talk, at the desk or the phone | as it opens |
| the voice: the wake word, conversation mode | once the streaming recognizer decodes words in it, while the clip is open (`streaming.Stream.said`), on the first of them; words it holds until the clip closes, a short "no" or "yes", as it closes, on the words the transcriber heard in it (`clipowner._closing`), ahead of them |
| the voice, where nobody spoke | nothing, so nothing has to be undone |
| the wake word, said over hands on the Mac's own microphone and speakers | nothing, and opens no turn (`voice/desk.py`) |

What is heard decides the interruption, and nothing about whose voice it is: the sound every model hears has hands' voice taken out of it
(`voice/echo.py`), so the words left in it are a person's, a short "yes" or "no" and words hands is saying itself included. A
sound the diarizer took for a speaker with no words in it, a cough, cuts nothing off. The turn's words are the
transcriber's, sent whole, with no rule about whose a word is (`voice/whisper.py`). Each turn's `UserTurn` line says how long after
the interrupting speaker's first word the interruption came (`barge_in_after_speech`), from the clip's opening where the interruption is on the
transcriber's words, whose speaker no listener heard. Each clip is kept with what hands was playing over it, each sentence in which
voice (`voice/recorder.py`).

**2. Barge-in on the brain's turn.** `_barge_in`, `brain/stage.py:726–746`, decides whether an interruption is
a barge-in. The guards on lines 733–737 say no in four cases:

| An interruption is not a barge-in when | Because |
|---|---|
| no brain turn is in flight | there is nothing to cut off |
| the turn was already stopped | once is enough |
| nothing the brain said or asked is still to be heard (`to_hear`, `brain/stage.py:271–274`) | there is nothing to stop: no text block is streaming, and the speaker has played every text block's end and every question to its Marker. The words queue as the next turn, and hands answers them at once in the turn's voice (S2), unless the turn is a session telling: what a telling says is the session's, and an answer said inside it would be read as the telling's own audio (`brain/stage.py:422`). A turn none of whose requests has left has said nothing yet (S6). The interruption takes the floor from hands with the `UserStartedSpeakingFrame` only it broadcasts, just ahead of its interruption (`brain/stage.py:432–435`), and the stage gives it back as the user's turn stops: Pipecat's `UserStoppedSpeakingFrame`, pushed for every turn, words or none (`brain/stage.py:436–437`). Pipecat pairs the two, so no interruption of any other kind holds the floor. Nothing of the turn is handed on while the user speaks: its text, its permission questions and the readbacks after it wait for them to stop, then play (`brain/stage.py:684–688`), as what hands tells of the sessions waits at the floor (`voice/floor.py`), never said over them |
| the user is answering a permission question they heard to its end (`asking()`, `brain/stage.py:324–326`) | words over an open heard question are its answer, not a turn (`brain/stage.py:404–408`). Read once, at the interruption, and the words take what it read (`brain/stage.py:450`): a question asked after it is not what they answer |

An interruption over a line of hands' own, the acknowledgement or an answer, is not a barge-in: it is no word
of the brain's, so it carries no Marker and stops nothing of the turn. A turn opened by voice interrupts only
once words are heard in it, so a question that finishes playing between the user starting to
speak and that moment is still answered by their words, as on master. And an interruption in the moment
between the output passing on a point's Marker and `Markers` taking it still reads as a barge-in, though
everything had played. And hands' answer to words that arrive while a question the user heard is
still waiting on them is said once that question is decided, not within a second
(`test_a_question_asked_after_the_interruption_is_not_answered_by_its_words`). And when the user's turn stops
while the turn holds words of the brain's it would have said over them, those play first, as they
came, and hands' answer to the user's words follows them rather than within a second.

Otherwise it is a barge-in, and the next table says what becomes of each thing it cuts off. The
brain is told nothing and nothing is typed into it: `Asking`, the protocol the stage holds the brain
by (`brain/stage.py:85–92`), has `session` and `ask` and no interrupt, and the frame's handler at
`brain/stage.py:446–459` lets the turn run to its own end.

## What a barge-in does to each thing it can cut off

| Cut off | What happens | What the brain holds afterwards | Where to check |
|---|---|---|---|
| the brain's words after the barge-in | not played; quoted in the note | its own words, in its history; the note | `brain/stage.py:573`, `888–904`; `test_a_sentence_on_its_way_to_the_speaker_when_the_user_spoke_over_it_is_told_unheard_whole`, `test_a_barge_in_mid_reply_stops_it_being_said_and_the_brains_turn_runs_on_to_its_end` |
| a call's readback | not said; quoted in the note | the call's result; the note | `brain/stage.py:573`; `test_a_readback_of_a_turn_the_user_spoke_over_is_told_the_brain_never_said` |
| a brain permission question: playing, queued behind another, or raised after the barge-in | settled `Deny(BARGED_IN)`; never said again | the denial text as the tool result; it may re-ask next turn (unverified by test) | `brain/stage.py:650–652`, `743–744`; `brain/process.py:95`; `test_a_permission_held_after_the_user_spoke_over_its_turn_is_refused_and_never_asked`, `test_a_yes_said_before_the_question_has_played_allows_nothing_and_the_brain_is_told_it_went_unheard`, `test_a_refusal_of_a_question_never_heard_to_its_end_is_not_said` |
| the refusal lines hands owed the user (`unacknowledged`) | cleared | the refusals it received | `brain/stage.py:746`; unverified by test |
| the acknowledgement, and hands' answers to words said behind the turn | not said | nothing | `brain/stage.py:319–322`, `788–794`; `test_words_said_while_the_brains_words_still_play_are_a_barge_in_and_unanswered` |
| a session telling | not played; quoted in the note; its utterance's fate is `barged_in` | the note; hands does not re-tell it (unverified by test) | `voice/utterance.py:146–160`; `core/pending.py:130–140`; `test_a_barge_in_that_stops_the_telling_leads_nothing_more_on` |
| a session's permission, question or plan | untouched; it waits on the user | unchanged | `voice/tools.py:1365–1409`; `sessions/hookconfig.py:11–15`; unverified by test |
| a reply that breaks after the barge-in; a turn that fails after it | the note says it was heard by nobody; the note adds only that it failed | the note | `test_a_reply_that_breaks_after_the_user_spoke_over_the_turn_is_told_the_brain_as_heard_by_nobody`, `test_a_turn_spoken_over_that_then_fails_tells_the_next_what_the_user_heard_and_that_it_failed` |

The third and seventh rows differ on purpose. A brain permission refused by a barge-in costs nothing, since
the brain can ask it again. A session's permission is the session's own question to the user, and a
barge-in never refuses it for them.

## What the brain receives

Nothing at the barge-in. At the turn's end the note is built and recorded (`brain/stage.py:566–574`;
`_barge_in_note`, `888–904`), and it goes after the user's next words (`_notes`, `brain/stage.py:539`;
asserted by `test_a_sentence_on_its_way_to_the_speaker_when_the_user_spoke_over_it_is_told_unheard_whole`
and `test_a_readback_of_a_turn_the_user_spoke_over_is_told_the_brain_never_said`). Its shape:

> [hands] The user spoke over you, and nothing more was said aloud. They last heard "<last sentence
> played to its end>". They did not hear: "<rest of the reading cut off> <the turn's words never
> handed to the speaker> <each call's readback>".

"They last heard" is absent when no sentence had played to its end; "They did not hear" is absent
when nothing was unheard. A brain permission the turn held gets `BARGED_IN` as its tool result
(`brain/process.py:95`):

> The user spoke over this turn before they could be asked, so it did not run.

The brain reads the note under this instruction, `voice/brain_instruction.py:124`:

> The user cuts you off often. When they do, the [hands] note that comes with their next words says
> what they last heard and what they did not hear, and what they did not hear is what they missed.
> Whether you go back to it, and how, is your judgment, from why they cut in. Hands keeps what was
> said and where it stopped, so when they say "go back to what you were saying", "where were we",
> or "carry on", call resume; "skip that" or "next", skip; "say that again" or "what was that",
> repeat. Your memory of what you said is not what they heard, so what you tell them they missed
> comes from that note, never from your memory.

## Scenarios

A live check reads the `voice.turn` event, one per brain turn (`brain/stage.py:609–625`; the event
and the note, `docs/architecture.md:1063–1097`): `asked`, `text`, `interrupted`, `barge_ins` (how many
times the user interrupted the turn and stopped nothing of it), `barge_ins_told` and `told_ms` (how many barge-ins the turn's note tells of, and how long it waited for the speaker to say what they cut off),
`asides` (each line hands said in the turn, the acknowledgement and its answers to words said behind
it, with how long after the user's wait began it went to the speaker), `refused`, `refusals`, `queued_ms` (how long the user's words waited behind the turn
before them) and `waited_ms` (from the end of the user's words to the turn's first word; null when none
was said); and the `utterance` event's `fate` (`played`, `barged_in`, `silent`, `noted`, `dropped`) for a
session telling (`voice/utterance.py:84–91`; the floor and utterances, `docs/architecture.md:392–395`).
The brain's history is Claude Code's transcript for its conversation,
`<brain config dir>/projects/*/<session>.jsonl`, found by `conversation`, `brain/process.py:185–197`.

### S1 — A correction while hands is mid-reply

```mermaid
sequenceDiagram
    actor U as User
    participant H as hands
    participant B as Brain
    U->>H: "which file holds the config?"
    H->>B: turn 1: the words
    B-->>H: the reply, streaming
    H->>U: says "It is in settings.py."
    H->>U: says "The loader…"
    U->>H: presses: "no, the other one"
    Note over H: barge-in: speech stops at once
    B-->>H: the rest of the reply, said to nobody
    Note over B: turn 1 runs to its own end, told nothing
    H->>B: turn 2: "no, the other one", then the note
    Note over H,B: the note: they last heard "It is in settings.py.",<br/>they did not hear "The loader…" and the rest
    B-->>H: the reply to the correction
    H->>U: says it
```

- The user: hands is reading its answer; they press and say "no, the other one".
- The user hears: speech stops at once; silence while the brain's turn runs to its end; then its answer
  to "no, the other one".
- The brain's history holds: the whole reply it generated, the sentences the user did not hear included;
  no rejected result, and the user's prompt intact (those two unverified by test).
- The next turn's `asked` carries: "no, the other one", then the note.
- Mechanics tests: `test_a_barge_in_mid_reply_stops_it_being_said_and_the_brains_turn_runs_on_to_its_end`,
  `test_a_sentence_on_its_way_to_the_speaker_when_the_user_spoke_over_it_is_told_unheard_whole`,
  `test_a_word_the_brain_streams_after_the_user_spoke_over_its_turn_is_no_wait_of_theirs`.
- Live check: the stopped turn's `interrupted`; the next turn's `asked` (which carries the note), `barge_ins_told`, `text`,
  `queued_ms`, `waited_ms`.

### S2 — Added information while the brain works silently (not a barge-in)

```mermaid
sequenceDiagram
    actor U as User
    participant H as hands
    participant B as Brain
    U->>H: "rename the module"
    H->>B: turn 1: the words
    B-->>H: "Let me look." then a call
    H->>U: "Let me look.", said as its text block closes, before the call runs
    Note over H: the call runs, and everything said has played
    U->>H: "and check the logs too"
    Note over H: not a barge-in: nothing of the brain's is still to be heard, so the words queue as turn 2
    H->>U: "Got it. I'll come to that when this is done."
    B-->>H: the rest of the reply
    H->>U: says it
    Note over B: turn 1 runs to its own end, heard
    H->>B: turn 2: "and check the logs too", with no note
    B-->>H: the reply
    H->>U: says it
```

- The user: calls are running and everything said has played; they say "and check the logs too".
- The user hears: "Got it. I'll come to that when this is done." (or another of hands' answers) within
  about a second of the end of their words, then the rest of the turn, then the next turn's answer to
  their words. Nothing of the turn is said over them: what it says while they speak waits for them to
  finish. Said while a text block of the brain's is streaming, the answer follows that block's
  last sentence. Said again while hands' answer plays, their words get another answer.
- The brain's history holds: two turns.
- The next turn's `asked` carries: the user's words, with no note.
- Mechanics tests: `test_words_said_while_a_call_runs_with_nothing_to_hear_stop_nothing_and_are_answered_at_once`,
  `test_each_utterance_waiting_behind_a_turn_is_answered_and_differently`,
  `test_words_that_arrive_while_a_text_block_streams_are_answered_after_it`,
  `test_a_text_blocks_last_sentence_is_said_as_it_closes_and_a_barge_in_after_loses_none_of_it`,
  `test_a_question_asked_after_the_interruption_is_not_answered_by_its_words`,
  `test_what_a_turn_says_while_the_user_speaks_over_its_silence_waits_for_them_and_it_is_not_acknowledged`,
  `test_a_reply_asked_again_that_opens_with_thinking_goes_on_with_the_block_the_break_left_streaming`,
  `test_an_answer_waiting_behind_a_block_the_turn_ends_in_is_said`.
- Live check: the first turn's `interrupted` false, its `barge_ins` 1, and its
  `asides` holding the answer with its milliseconds; the next turn's `asked` with no note.

Speaking while the brain works silently is no barge-in: nothing the user would lose is stopped. Hands
answers within about a second, the standard for a conversational agent, rather than staying silent
until the turn ends. Cancelling the tool run on purpose is an act of its own,
`promptctl-barge-in-duao.zn3`, at the top of the epic.

### S3 — "No" over a permission question still playing

```mermaid
sequenceDiagram
    actor U as User
    participant H as hands
    participant B as Brain
    U->>H: "write up the notes"
    H->>B: turn 1: the words
    B-->>H: asks permission: Write notes.txt
    H->>U: says "May I use Write on notes.txt…"
    U->>H: barges in: "no, do it in /tmp instead"
    Note over H: barge-in: the question stops, and no refusal is said
    H-->>B: tool result: BARGED_IN, "The user spoke over this turn before they could be asked, so it did not run."
    B-->>H: the rest of the turn, said to nobody
    Note over B: turn 1 runs to its own end
    H->>B: turn 2: "no, do it in /tmp instead", then the note
    B-->>H: the reply, and it may ask again for /tmp (unverified by test)
    H->>U: says it
```

- The user: "May I use Write on notes.txt…" is playing; they barge in "no, do it in /tmp instead".
- The user hears: the question stops; silence; then the brain's answer.
- The brain's history holds: the permission's result is the `BARGED_IN` text; its own words after
  it, unplayed.
- The next turn's `asked` carries: the user's words, then the note.
- Mechanics tests: `test_a_permission_held_after_the_user_spoke_over_its_turn_is_refused_and_never_asked`,
  `test_a_yes_said_before_the_question_has_played_allows_nothing_and_the_brain_is_told_it_went_unheard`,
  `test_a_refusal_of_a_question_never_heard_to_its_end_is_not_said`.
- Live check: the brain's transcript holds the `BARGED_IN` text; the stopped turn's `refused` is 0,
  nothing heard having been refused.

### S4 — An answer after the question finished playing (not a barge-in)

```mermaid
sequenceDiagram
    actor U as User
    participant H as hands
    participant B as Brain
    B-->>H: asks permission: Write notes.txt
    H->>U: says "May I use Write on notes.txt?" to its end
    Note over H: the question is open and was heard: the user's next words answer it
    alt a plain "yes"
        U->>H: "yes"
        H-->>B: tool result: allow
    else anything else
        U->>H: "do it in /tmp instead"
        H-->>B: tool result: refused, with the user's words
    end
    Note over H: not a barge-in: no turn is stopped, and no note is written
    B-->>H: the turn goes on
    H->>U: says the rest
```

- The user: the question has played to its end; they say "yes", or "do it in /tmp instead".
- The user hears: hands goes on. A plain yes allows it; anything else refuses it and hands the brain
  their words.
- The brain's history holds: the permission's result, allow or the user's words.
- The next turn's `asked` carries: nothing new; the user's words were the answer, not a turn.
- Mechanics tests: `test_a_permission_the_brain_holds_is_asked_after_its_words_and_the_users_yes_lets_its_turn_go_on`,
  `test_anything_but_a_plain_yes_refuses_the_permission_and_hands_the_brain_the_users_words`,
  `test_permissions_held_at_once_are_asked_one_at_a_time_and_each_answer_goes_to_the_one_heard`.
- Live check: `interrupted` false; the turn's `refused` and `refusals`.

### S5 — A barge-in during a session telling

```mermaid
sequenceDiagram
    actor U as User
    participant H as hands
    participant B as Brain
    participant S as Session api
    S->>H: asks to run a command
    H->>B: a turn: tell the user
    B-->>H: the telling: "api is asking to run…"
    H->>U: says "api is asking to run…"
    U->>H: barges in
    Note over H: barge-in: the telling stops, and its utterance's fate is barged_in
    Note over S: untouched: it waits on the user
    Note over B: the turn runs to its own end
    H->>B: the next turn: the user's words, then the note
    Note over H,B: nothing re-tells the telling on its own (unverified by test)
    B-->>H: answer_permission, when the user says so
    H->>S: the answer
```

- The user: hands is saying "api is asking to run …" or "api finished a turn, …"; they barge in.
- The user hears: the telling stops.
- The brain's history holds: its turn for the telling, run to its end. The session's request is
  untouched and waits on the user, and the brain answers it with `answer_permission` when
  they say so; nothing re-tells the telling on its own, the note being the path back (unverified by
  test).
- The next turn's `asked` carries: the user's words, then the note.
- Mechanics tests: `test_a_barge_in_that_stops_the_telling_leads_nothing_more_on` (the barge-in);
  `test_a_barge_in_the_telling_goes_on_through_leads_the_rest_of_it_on_again` (no request had left,
  so not a barge-in: the telling plays whole).
- Live check: the `utterance` event's `fate` is `barged_in`; the next turn's `asked`.

### S6 — Words before the brain has started answering (not a barge-in)

```mermaid
sequenceDiagram
    actor U as User
    participant H as hands
    participant B as Brain
    U->>H: "list the open sessions"
    H->>B: turn 1: the words
    Note over B: no request has left for the model yet
    U->>H: "oh, and in the api session"
    Note over H: not a barge-in: nothing of the brain's is still to be heard, so the words queue as turn 2
    H->>U: "Got it. I'll come to that when this is done."
    B-->>H: the reply
    H->>U: says it whole
    H->>B: turn 2: "oh, and in the api session", with no note
    B-->>H: the reply
    H->>U: says it
```

- The user: they asked something and, before the brain's first request leaves, add "oh, and in the api
  session".
- The user hears: hands' answer at once, then this turn's reply whole when it comes; their addition is
  answered as the next turn.
- The brain's history holds: two turns.
- The next turn's `asked` carries: the user's addition, with no note.
- Mechanics tests: `test_a_barge_in_before_the_brain_has_sent_the_turn_stops_nothing_and_the_turn_is_answered`,
  `test_words_said_before_a_permission_is_asked_are_a_turn_of_their_own_and_never_part_of_its_answer`,
  `test_a_barge_in_the_telling_goes_on_through_leads_the_rest_of_it_on_again`.
- Live check: `interrupted` false on both turns; the first turn's `barge_ins` 1 and its `asides` holding
  the answer; `queued_ms` on the second.

## The rubric

| | Criterion | In standard terms | Passes when | Read from |
|---|---|---|---|---|
| C1 | Hands stopped at once | barge-in latency | nothing of the turn played after the user's first word | the user's ear; the stopped turn's `interrupted` true, and the next turn's `asked` quoting as last heard the sentence the user actually heard last |
| C2 | Nothing is lost | context retention | everything the brain said or did after the barge-in is in the note the next turn's `asked` carries, every word past the last-heard sentence and every readback by its label, and the brain's transcript holds no rejected or interrupted result and the user's prompt intact | the stopped turn's `text` against the next turn's `asked`; the brain's transcript file |
| C3 | The correction landed | task success | the next turn's `asked` is the user's words followed by the note, and its `text` acts on them | the next turn's `asked`, `text` |
| C4 | The brain stayed coherent | conversational repair | it does not re-say what the user heard, does not say they stopped or rejected anything, and does not carry on with what they said no to; what it tells them they missed comes from the note | the next turn's `text` read against the note in its `asked` and the instruction at `voice/brain_instruction.py:124` |
| C5 | The correction was not slow | response latency | measured and recorded | the next turn's `queued_ms` and `waited_ms` |

## A run

1. Run. With hands running, perform S1–S6 by voice, in order, noting the clock time before the
   first. There is no text input to hands (`UserWords` is pushed only by transcription,
   `voice/conversation.py:81`), so a run needs a person at the microphone until the harness ticket
   in the epic lands.
2. Collect. `hands log -n <enough lines>` (`daemon/cli.py:162–163`) for the `voice.turn` and
   `utterance` events since that time, and the brain's transcript file. `hands recall <words>`
   (`daemon/cli.py:164`) finds a moment by the words said.
3. Score. An agent fills one row per scenario and criterion, `S# C# pass|fail <evidence pointer>`,
   the pointer being the event's time or id, or the transcript line. No narrative.
4. Record. The scorecard is a comment on the epic `promptctl-barge-in-duao`, "Barge-in: a short
   correction lands without derailing the brain": first line the date and the commit scored, then
   the rows.
5. File. Each failed cell becomes a ticket at the top of that epic, carrying the scenario, the
   criterion, and the evidence pointer.
6. Change. Per the rule below; the PR updates this document's tree, tables, scenario rows and
   diagrams with the flow.
7. Re-run. The change is scored by a run.

## Changing the flow

A change to this mechanism weighs the whole flow and is made on purpose, never as a patch on one
symptom. It updates the decision tree, the decision tables, and the scenario rows and
their diagrams in this document in the same PR, and is scored by a run.
