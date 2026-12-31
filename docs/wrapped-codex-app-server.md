# What the wrapped Codex app-server can do

The relay sits on the newline-delimited JSON-RPC connection between Codex
Desktop and its bundled app-server. It lets you observe that connection and
issue a request or notification on it. Every socket represents one connection
to one app-server process. Start by finding the server that owns the work.

The checked Mac had ChatGPT Desktop **26.1218.102019**, bundled **Codex
0.180.0-alpha.5.1**, and the relay with per-process socket selection
(`379e5f4e`). Examples below use that build's method names. The live check
and the disposable check used the same bundled binary.

## Get started

1. Build the relay and launch a separate Desktop profile using the
   [relay setup](codex-relay.md). If Desktop already runs through the relay,
   get the actual socket paths from the launch record or the relay's stderr.
   When two servers start, the second may use a PID-suffixed path.
2. Ask each relevant socket what it owns. Use exact thread IDs for operations
   on a chat. For an active turn, get its turn ID from an event or a current
   read from that same server. Stored history and currently loaded threads
   answer different questions.
3. Start a watcher on the owning socket before making a request whose result
   will arrive through events. Output is frame metadata by default.
   `--payload` adds JSON to new frames for a closer look at a disposable
   conversation.

```sh
relay="$PWD/build/hands-codex-relay"
socket="/path/from/the/relay/launch/relay.sock"

"$relay" request "$socket" to-server thread/loaded/list '{}'
"$relay" watch "$socket"
```

The watch command shows a small recent window and streams new frames. In a
second terminal, get the versions supported by this server's voice inventory.

```sh
"$relay" request "$socket" to-server thread/realtime/listVoices '{}' |
  jq '.result.voices | {v1: (.v1 | length), v2: (.v2 | length), v3: (.v3 | length)}'
```

`request` prints the RPC reply and exits nonzero for an RPC error or relay
failure. `notify` sends a message without waiting for an RPC reply.
`to-server` addresses Codex, and `to-desktop` addresses Desktop. Requests
made through the relay get their own IDs. Replies to those IDs return to
the requester. Desktop continues to receive its ordinary replies and
notifications. Use the same socket when matching request IDs and continuation
events. See the [relay command and launch details](codex-relay.md).

### Find the exact message shape

Use the installed binary that matches your server. Export the schema to a
scratch directory and search for the method or event named in the guide.

```sh
codex_bin="/Applications/ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS/codex"
schema_dir="$(mktemp -d)"
"$codex_bin" app-server generate-json-schema --out "$schema_dir/default"
"$codex_bin" app-server generate-json-schema --experimental --out "$schema_dir/experimental"
rg -n 'turn/steer' "$schema_dir/experimental/ClientRequest.json"
```

Read `ClientRequest.json` for client calls, `ServerRequest.json` for requests
you must answer as a client, `ServerNotification.json` for events, and the
linked request and response definitions for fields. A schema entry establishes
that the build includes the shape. Runtime eligibility can depend on the
connection's initialization, feature flags, model, account, or managed
configuration.

If you control a new stdio connection, send `initialize` with `clientInfo`
and the capabilities you need, then send the `initialized` notification.
Enable `capabilities.experimentalApi` during initialization for experimental
methods. A relay into Desktop uses the connection Desktop already initialized.
The [App Server protocol guide][protocol] has the handshake, pagination rules,
and worked JSON-RPC examples.

## Capability map

| What an agent wants to do | Where to look | What matters at the boundary |
| --- | --- | --- |
| Find work and recover context | `thread/loaded/list`, `thread/list`, `thread/read`, `thread/turns/list`, `thread/items/list`, experimental `thread/search` and `thread/timeline/list` | Loaded work belongs to the server behind the socket. Stored history may be readable without loading or resuming the thread. Use pagination for long histories. |
| Create, resume or organize work | `thread/start`, `thread/resume`, `thread/fork`, `thread/name/set`, `thread/metadata/update`. For project and section operations, see `project/*`, `threadSection/*`, and `thread/section/move` | Carry forward the returned thread ID. Loading a thread affects backend state. Project operations and some organization features depend on API opt-in. |
| Manage a thread's goal, context, history or attachments | `thread/goal/*`, `thread/compact/start`, `thread/inject_items`, `thread/revert`, `thread/attachment/*`, experimental `thread/memory/*` and `thread/memoryMode/set`. See also `thread/archive`, `thread/unarchive`, and `thread/delete` | Context injection appends stored items. Reverting a paginated history changes the conversation history. Code and filesystem changes are separate. Archive and delete have different effects. |
| Start, steer, stop or review a turn | `turn/start`, `turn/steer`, `turn/interrupt`, `review/start` | `turn/steer` requires the expected active turn ID. The same turn continues. Interrupt and completion are lifecycle events. Review commands start a reviewer for a chosen target. |
| Queue work for later | Experimental `thread/queue/*` | Look here to list, add, edit, reorder, remove, or start queued submissions. Separate queue acceptance from the new turn and its final outcome. |
| Follow progress and results | `thread/status/changed`, `turn/started`, `turn/completed`, `item/started`, `item/completed`, `item/agentMessage/delta`, plan and diff updates, command output, token usage and error notifications | Join events using the thread, turn, and item IDs. An RPC reply to `turn/start` can arrive before work finishes. Use `turn/completed` and its status to establish the outcome. |
| Use realtime voice and hand work to Codex | `thread/realtime/start`, `appendAudio`, `appendText`, `appendSpeech`, `list`, `listVoices`, `stop`, and realtime notifications | Experimental. See [Realtime voice](#realtime-voice). |
| See or answer an approval or a question | `item/commandExecution/requestApproval`, `item/fileChange/requestApproval`, `item/permissions/requestApproval`, `item/tool/requestUserInput`, `mcpServer/elicitation/request` | The server initiates these calls. A proper client answers the original request ID. Observe `serverRequest/resolved` and the item outcome. The relay CLI currently observes pending requests and offers injection of new messages. See [Expected limitations](#expected-capabilities-with-limits). |
| Supply tools to the agent or inspect extensions | `thread/start` dynamic tools and `item/tool/call`. For extensions, see `skills/list`, `hooks/list`, `plugin/*`, `marketplace/*`, `app/list`, `mcpServerStatus/list`, `mcpServer/resource/read`, `mcpServer/tool/call` | Discover what is installed and enabled on the connected server. Client-provided tools require a client that can answer callbacks. Plugin installation, configuration and tool invocation change server-side state. |
| Work with host files and processes | `fs/*`, `fuzzyFileSearch`, `command/exec` and its write/resize/terminate operations, `thread/shellCommand`, experimental `process/*` and background terminal operations | Paths and running processes belong to the applicable host or environment. Check the selected execution policy and whether the operation runs inside or outside a thread's turn. |
| Inspect or change models, permissions and config | `model/list`, `modelProvider/*`, `permissionProfile/list`, `experimentalFeature/*`, `config/read`, `config/value/write`, `config/batchWrite`, `configRequirements/read`, thread and turn settings | Prefer asking the connected host what it exposes. Managed requirements, allowed providers and experimental flags can change the effective behavior. |
| Handle account, usage, import and service state | `account/read`, `account/login/*`, `account/rateLimits/read`, `account/usage/read`, `account/voiceSettings/*`, `externalAgentConfig/*`. See the account, user-verification, and diagnostic families in the schema | Signed-in state and workspace eligibility are specific to that server. Use metadata reads for inspection. Start account changes, imports, account verification or feedback workflows only as deliberate operations. |
| Attach environments, pair clients, or support advanced clients | Experimental `environment/*`, `thread/environment/attach`, `remoteControl/*`, session sampling and collaboration settings, plus platform setup and attestation in the schema | These are server-managed facilities with their own gates. A local relay socket does not itself enroll a remote client, start a separate host, or share the owner's live work with a different app-server. |

The map is based on the shipped normal and experimental protocol inventories,
the [upstream protocol guide][protocol], and representative calls described
below. For a specialized operation, use the schema and the
[app-server implementation and tests][implementation]. Presence in the map
is a discovery pointer. Check the evidence and limits before relying on a
workflow in Hands.

## Realtime voice

There are three separate questions.

1. **Can the app-server describe voices and start or attach a session?**
   `thread/realtime/listVoices` worked through the installed Desktop relay.
   For session setup, look at `ThreadRealtimeStartParams` in the experimental
   export. It selects a thread, an output modality, and optionally a protocol
   version, model, and transport. The inspected build lists WebSocket, WebRTC
   SDP offer, and an existing call as transport choices. Watch
   `thread/realtime/started`, `sdp`, `error`, and `closed` as applicable.
2. **Where do microphone audio, playback, and transcripts travel?**
   Look at `thread/realtime/appendAudio`, output-audio and transcript events
   for app-server-carried media and text. A WebRTC or already-negotiated call
   can carry audio on its separate media connection. An attach request on
   stdio can identify that connection without carrying its audio samples.
3. **What does the voice conversation hand to a Codex turn?**
   Inspect the caller's realtime and turn events together. The start schema
   has client-managed and automatic handoff options. Verify who initiates
   the work, which thread and turn receive it, and how the result returns
   to the voice session before relying on a particular handoff mode.

See the [realtime protocol types][realtime-types] and
[upstream realtime tests][realtime-tests] for supported parameters, event
order, and mock-provider examples. The Desktop voice product can choose a
specific start route. The guide's current live evidence establishes a voice
catalogue response. Starting, talking to, and receiving audio from a realtime
session through our own client remain open.

## Expected capabilities with limits

| A reasonable expectation | The observed or documented boundary |
| --- | --- |
| Select a chat window or bring it to the foreground | The checked app-server protocol deals with backend threads. Its inventory exposes loading, resuming and reading a thread, with no command for Desktop window selection. |
| Control any open chat through whichever socket responds first | On the inspected Desktop both sockets answered. Only one listed the target chat as loaded. Query ownership before sending active-turn operations. |
| Treat a request reply as proof that work finished | The disposable `turn/start` returned a turn ID. Separate `turn/completed` traffic established the outcome. A relay timeout is a missing receipt and does not establish whether work reached the server. |
| Answer or rewrite an approval Desktop is already handling using relay `request` | The observed request has a server-assigned ID. The current relay `request` generates its own ID. `notify` has no ID. The CLI exposes neither replying to the existing Desktop request nor replacing or dropping a forwarded message. A client that owns the connection can implement the upstream approval response. |
| Capture the audio of every Desktop voice call from stdio | The realtime transport shapes include WebRTC and an existing call. Their media can travel separately. The relay's capture covers the frames that go through its stdio connection. |
| Use the relay socket as a native Codex client transport | The relay socket speaks the documented relay control commands. Codex's own `--listen` socket and its client handshake are a separate interface. |

## How this guide was verified

Checked with the running wrapped Desktop on the signing Mac and a disposable
app-server. The corresponding work and findings are under Lit epic
`promptctl-wrapped-codex-api-83c3`.

| Evidence | How to reproduce | Result on the checked build |
| --- | --- | --- |
| Capability inventory | Generate both schemas as shown above. Review the client methods, server requests and notifications against the capability map and upstream examples. | The exports had 111 client requests by default and 197 with experimental entries, alongside 10 server requests and 88 notification shapes. Counts are an inventory cross-check, with capabilities as the guide's unit of coverage. |
| Live server ownership and reading | With the relay already running, issue `thread/loaded/list` on each socket. Check that the chosen test thread ID appears on the owning socket. Call `thread/read` there with `includeTurns:false` and compare the returned thread ID. | The two sockets reported ten and zero loaded threads at the time of the check. The target was present on the first, and its metadata read returned the same ID without returning turns. |
| Live model and voice discovery | On the checked live socket, run `model/list` and `thread/realtime/listVoices` with an empty parameter object. Inspect counts. | Nine models were returned. The server supplied nine V1, ten V2 and 26 V3 voice entries. The logged metadata window contained no Desktop-initiated realtime traffic during this investigation. |
| Disposable turn and failure behavior | Run the bundled binary behind the relay on stdio with a fresh Codex home and a loopback Responses fixture. Initialize the client with experimental API access. Via the relay, call `thread/start`, `thread/name/set`, `thread/loaded/list` and `turn/start`. Read the client's event stream, match `turn/completed` by ID, then call `turn/steer` for that completed ID. | Thread discovery and metadata read worked. One exact test input reached the loopback provider, and the matching completion had status `completed`. Steering after completion returned `no active turn to steer`. |

The disposable fixture completed one Responses turn over loopback. It sent a
response-created event, one assistant text item and a completed response. The
test compared the provider's input with the submitted text and the client's
completion ID with the RPC result. For the live checks, only read-only
requests were issued. No live voice call, interrupt, approval, configuration
change or account change was attempted.

## Open questions

- **Starting voice in our own client.** Which realtime transport, model and
  account requirements let a separate Hands client start a session and hear a
  response on this build? Try one short exchange on a disposable thread with
  the account and transport chosen explicitly. Capture the session lifecycle
  and the arrival of audio.
- **Desktop voice routing.** Which Desktop voice start and handoff messages
  appear on these sockets during an actual call? First identify the owner
  with a typed turn, then trace a voice start, a delegated action and a stop
  on both sockets. Treat activity on a separate media connection as a
  separate piece of evidence.
- **Voice interruption and delegation.** Do stopping speech, stopping a
  Codex turn, and closing the call leave the same work running? Compare the
  realtime-closed or interruption events with the status of the delegated
  turn in a disposable conversation. This affects what Hands can tell the
  user after they interrupt it.
- **Owning approvals and subscriptions.** Which callback and subscription
  behaviors carry over when Hands owns the app-server connection? Verify a
  harmless approval that the client declines and compare the original
  request ID, resolution event, and resulting item state.

When the bundled binary changes, regenerate the protocol exports. Revisit
capabilities whose entry points or prerequisites changed, plus the workflows
Hands relies on. Put new evidence or unresolved behavior next to the
capability it changes.

[protocol]: https://learn.chatgpt.com/docs/app-server
[implementation]: https://github.com/openai/codex/tree/main/codex-rs/app-server
[realtime-types]: https://github.com/openai/codex/blob/main/codex-rs/app-server-protocol/src/protocol/v2/realtime.rs
[realtime-tests]: https://github.com/openai/codex/blob/main/codex-rs/app-server/tests/suite/v2/realtime_conversation.rs
