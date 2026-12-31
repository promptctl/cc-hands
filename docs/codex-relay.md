# Observe Codex Desktop's app-server

See the [wrapped app-server capability guide](wrapped-codex-app-server.md) for
what you can do through the relay, what was verified, and where to find protocol details.

Build the relay from the checkout.

```sh
mkdir -p build
(cd fritter && go build -o ../build/hands-codex-relay ./codexrelay)
```

On macOS, start a separate copy of Desktop with disposable Electron and Codex
data. Its Git workspace and login start empty. The original Desktop can stay
open. Adjust the two bundle paths if you have a standalone Codex installation.

```sh
relay="$PWD/build/hands-codex-relay"
test_root="$(mktemp -d /private/tmp/hands-codex-relay.XXXXXXXX)"
mkdir "$test_root/desktop" "$test_root/codex"
app="/Applications/ChatGPT.app"
bundled="$app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS/codex"

/usr/bin/open -n \
  --env "CODEX_ELECTRON_USER_DATA_PATH=$test_root/desktop" \
  --env "CODEX_HOME=$test_root/codex" \
  --env "CODEX_CLI_PATH=$relay" \
  --env "CODEX_APP_SERVER_FORCE_CLI=1" \
  --env "HANDS_CODEX_REAL=$bundled" \
  --env "HANDS_CODEX_SOCKET=$test_root/relay.sock" \
  -a "$app" --args "--user-data-dir=$test_root/desktop"
```

Once Desktop has launched the server, run the observer in the same shell.

```sh
"$relay" watch "$test_root/relay.sock"
```

If another app-server already owns that socket, the new relay uses
`<socket>.<relay-pid>` (and adds a short suffix if that path is also occupied).
It prints the selected path to stderr; use that path with `watch`, `request`,
and `notify` for that app-server.

The observer shows recent frame metadata and follows new traffic in both
directions. Add `--payload` to examine the full JSON of live frames, which can
include conversation text and media data. WebRTC audio sent directly between
the client and the realtime service travels on its own connection.

In another terminal, use the same socket path to send a read-only request.

```sh
"$relay" request "$test_root/relay.sock" to-server thread/loaded/list '{}'
"$relay" request "$test_root/relay.sock" to-server thread/realtime/listVoices '{}'
```

Use `to-desktop` for a method handled by Desktop. Use `notify` for a method
without a reply. The relay routes each injected request's response back to
its caller. Normal Desktop requests and replies keep their original IDs.

Quit the test instance when done. Launch Desktop normally for an ordinary
session, or launch the signed-in profile with just the four wrapper options
(`CODEX_CLI_PATH`, `CODEX_APP_SERVER_FORCE_CLI`, `HANDS_CODEX_REAL`, and
`HANDS_CODEX_SOCKET`) after quitting that profile. Each Desktop process
must start with its own socket path.
