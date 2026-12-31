# What the wrapped Codex app-server can do

The relay sits on the newline-delimited JSON-RPC connection between Codex
Desktop and its bundled app-server. It lets you observe that connection and
issue a request or notification on it. Every socket represents one connection
to one app-server process. Start by finding the server that owns the work.

The checked Mac had ChatGPT Desktop **26.1218.102019**, bundled **Codex
0.180.0-alpha.5.1**, and the relay with per-process socket selection
(`379e5f4e`). Examples below use that build's method names. The live and
disposable checks used the same bundled binary. The source follow-up used the
[matching upstream release][release].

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
"$codex_bin" --version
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
| Queue work for later | Experimental `thread/queue/*` | List, add, edit, reorder, remove, or start queued submissions. On an idle loaded thread, `start` can take the head or select a submission by ID. A busy rejection preserves the queue. See the [queue workflow tests][queue-tests]. |
| Follow progress and results | `thread/status/changed`, `turn/started`, `turn/completed`, `item/started`, `item/completed`, `item/agentMessage/delta`, plan and diff updates, command output, token usage and error notifications | Join events using the thread, turn, and item IDs. An RPC reply to `turn/start` can arrive before work finishes. Use `turn/completed` and its status to establish the outcome. |
| Use realtime voice and hand work to Codex | `thread/realtime/start`, `appendAudio`, `appendText`, `appendSpeech`, `list`, `listVoices`, `stop`, and realtime notifications | Experimental. Covers session setup, media routing, Codex handoff, and stored voice history. See [Realtime voice](#realtime-voice). |
| See or answer an approval or a question | `item/commandExecution/requestApproval`, `item/fileChange/requestApproval`, `item/permissions/requestApproval`, `item/tool/requestUserInput`, `mcpServer/elicitation/request` | The server initiates these calls. A proper client answers the original request ID. Check the item outcome separately from `serverRequest/resolved`. The relay CLI currently observes pending requests and offers injection of new messages. See [Expected limitations](#expected-capabilities-with-limits). |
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

Start with an experimental-enabled client and a loaded disposable thread.
Watch the owning connection, then call `thread/realtime/start`. The reply
acknowledges the request. Check `thread/realtime/started` for the session ID
and protocol version, `thread/realtime/sdp` when negotiating WebRTC, and the
error and closed events for failures and teardown. Confirm media separately
by receiving an audio event or WebRTC audio on the selected path.
[Startup test][realtime-start-tests], [Backend failure test][realtime-start-failure-test]

| What the client is trying to do | What the checked release implements |
| --- | --- |
| Send and receive audio through app-server | Use the WebSocket route with `thread/realtime/appendAudio` for input and `thread/realtime/outputAudio/delta` for output where the selected version supports those events. `appendText` submits text as user input. The V2 test sends audio and text in and receives audio and transcript events back. [WebSocket media test][realtime-media-test] |
| Let the client handle playback and microphone audio with WebRTC | Supply the WebRTC offer to `start` and apply the SDP answer from the event stream. The peer connection carries media. A stdio relay can observe app-server signaling. [WebRTC test][realtime-start-tests] |
| Connect Codex to a call the client already negotiated | Pass the call ID via `existingCall` to attach a backend sideband to that call. The checked release supports V1 and V3 on this route. The client creates and configures the call, including its model and prompt. The attachment reuses that configuration. [Existing-call tests][realtime-attach-tests] |
| Let voice delegate work or choose which result to say | Follow realtime events together with `turn/*` and item events on the same thread. The upstream tests cover voice asking Codex to work, and V3 delivery modes that control which turn output is speakable. In the V1 client-managed handoff test, Codex still completes its turn, and the client chooses the text to forward with `appendSpeech`. [V3 routing test][realtime-routing-test], [V1 client-managed test][realtime-client-managed-test] |
| Recover what happened in a voice conversation | `thread/realtime/list` pages persisted realtime records for a thread, optionally scoped to a session. `thread/timeline/list` is the mixed conversation view for placing speech and delegated work alongside turn items. Watch the live events for the current exchange and use history for records the server persisted. [History reader][realtime-history], [Timeline tests][realtime-timeline-tests] |

Closing realtime with `thread/realtime/stop` and interrupting a Codex turn
with `turn/interrupt` are separate controls. Track the session's closed
event and the turn's completion status separately. For a Hands client, the
first end-to-end milestone is a single exchange with audible output on a
chosen transport. The local evidence so far covers voice discovery. The
behavior above comes from the matching release's [protocol types][realtime-types]
and tests using controlled providers.

## Expected capabilities with limits

| A reasonable expectation | The observed or documented boundary |
| --- | --- |
| Select a chat window or bring it to the foreground | The checked app-server protocol deals with backend threads. Its inventory exposes loading, resuming and reading a thread, with no command for Desktop window selection. |
| Control any open chat through whichever socket responds first | On the inspected Desktop both sockets answered. Only one listed the target chat as loaded. Query ownership before sending active-turn operations. |
| Treat a request reply as proof that work finished | The disposable `turn/start` returned a turn ID. Separate `turn/completed` traffic established the outcome. A relay timeout is a missing receipt and does not establish whether work reached the server. |
| Answer or rewrite an approval Desktop is already handling using relay `request` | The observed request has a server-assigned ID. The current relay `request` generates its own ID. `notify` has no ID. The CLI exposes neither replying to the existing Desktop request nor replacing or dropping a forwarded message. A client that owns the connection can implement the upstream approval response. |
| Capture the audio of every Desktop voice call from stdio | The realtime transport shapes include WebRTC and an existing call. Their media can travel separately. The relay's capture covers the frames that go through its stdio connection. |
| Attach to an arbitrary live call and change its model or prompt | `existingCall` needs an already-negotiated call ID. Attachment rejects options such as `model`, `prompt`, and `initialItems`. The installed stdio schema exposes the call ID for this transport. [Existing-call tests][realtime-attach-tests] |
| Use the relay socket as a native Codex client transport | The relay socket speaks the documented relay control commands. Codex's own `--listen` socket and its client handshake are a separate interface. |

### Implementing a client callback

On a connection that Hands controls, read the approval or question in
`ServerRequest.json` and return the corresponding JSON-RPC result with the
original request ID. The approval callback also checks that the connection
was an eligible recipient. Track the action's item or turn status to tell
whether it ran. Use a disposable thread when checking a decline.
[Callback handling][client-callbacks]

## How this guide was verified

Checked with the running wrapped Desktop on the signing Mac and a disposable
app-server. The corresponding work and findings are under Lit epic
`promptctl-wrapped-codex-api-83c3`.

| Evidence | How to reproduce | Result on the checked build |
| --- | --- | --- |
| Capability inventory | Generate both schemas as shown above. Review the client methods, server requests and notifications against the capability map and upstream examples. | The exports had 111 client requests by default and 197 with experimental entries, alongside 10 server requests and 88 notification shapes. Counts are an inventory cross-check, with capabilities as the guide's unit of coverage. |
| Matching upstream implementation | Get the server version, open the matching [release tag][release], and follow the capability links to the handlers and focused tests. | Source and upstream test assertions establish the transport, handoff, history, queue and callback behavior described above. Those suites were read for this guide. Hands relay behavior was checked by the separate live and disposable probes below. |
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
- **Voice interruption during delegated work.** With the chosen Hands
  transport, stop one exchange while a disposable delegated turn is active.
  Record what happens to playback and whether the turn completes, is
  interrupted, or needs an explicit interrupt.
- **Approval from a Hands-owned client.** Run one harmless approval request
  and decline it. Check that Hands receives the request on its connection,
  that the reply clears the original ID, and that the resulting item
  reflects the decline.

When the bundled binary changes, regenerate the protocol exports and update
the upstream release pin. Use the repository's `app-server/tests/suite/v2`
for workflow examples and `app-server/src/request_processors` for runtime
prerequisites. Revisit capabilities whose entry points or prerequisites
changed, plus the workflows Hands relies on. Put new evidence or unresolved
behavior next to the capability it changes.

[protocol]: https://learn.chatgpt.com/docs/app-server
[implementation]: https://github.com/openai/codex/tree/main/codex-rs/app-server
[release]: https://github.com/openai/codex/tree/rust-v0.180.0-alpha.5.1/codex-rs/app-server
[realtime-types]: https://github.com/openai/codex/blob/60f833706f78dd3b923817d27484e6c6b1d79684/codex-rs/app-server-protocol/src/protocol/v2/realtime.rs
[realtime-start-tests]: https://github.com/openai/codex/blob/60f833706f78dd3b923817d27484e6c6b1d79684/codex-rs/app-server/tests/suite/v2/realtime_conversation.rs#L2273
[realtime-start-failure-test]: https://github.com/openai/codex/blob/60f833706f78dd3b923817d27484e6c6b1d79684/codex-rs/app-server/tests/suite/v2/realtime_conversation.rs#L4169
[realtime-media-test]: https://github.com/openai/codex/blob/60f833706f78dd3b923817d27484e6c6b1d79684/codex-rs/app-server/tests/suite/v2/realtime_conversation.rs#L3518
[realtime-attach-tests]: https://github.com/openai/codex/blob/60f833706f78dd3b923817d27484e6c6b1d79684/codex-rs/app-server/tests/suite/v2/realtime_conversation.rs#L2531
[realtime-routing-test]: https://github.com/openai/codex/blob/60f833706f78dd3b923817d27484e6c6b1d79684/codex-rs/app-server/tests/suite/v2/realtime_conversation.rs#L3352
[realtime-client-managed-test]: https://github.com/openai/codex/blob/60f833706f78dd3b923817d27484e6c6b1d79684/codex-rs/app-server/tests/suite/v2/realtime_conversation.rs#L2832
[realtime-history]: https://github.com/openai/codex/blob/60f833706f78dd3b923817d27484e6c6b1d79684/codex-rs/app-server/src/request_processors/realtime_history.rs#L13
[realtime-timeline-tests]: https://github.com/openai/codex/blob/60f833706f78dd3b923817d27484e6c6b1d79684/codex-rs/app-server/tests/suite/v2/realtime_conversation.rs#L1212
[queue-tests]: https://github.com/openai/codex/blob/60f833706f78dd3b923817d27484e6c6b1d79684/codex-rs/app-server/tests/suite/v2/thread_queue.rs#L659
[client-callbacks]: https://github.com/openai/codex/blob/60f833706f78dd3b923817d27484e6c6b1d79684/codex-rs/app-server/src/outgoing_message.rs#L809
