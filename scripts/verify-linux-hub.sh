#!/usr/bin/env bash
# Exercise an installed hub and a separate session host. The caller supplies the model cache
# fill-linux-hub-cache.sh filled, an installed hands environment on PATH, and the mock of Anthropic's API's
# executable (tests/mockrelease.py installs it).
set -euo pipefail
cache=${1:?usage: verify-linux-hub.sh CACHE MOCK}
mock=${2:?usage: verify-linux-hub.sh CACHE MOCK}
cache=$(cd "$cache" && pwd)
root=$(mktemp -d)
repo=$(cd "$(dirname "$0")/.." && pwd)
hook="$repo/plugin/hooks/spool.sh"
hub_pid= host_pid= model_pid=
cleanup() {
  local status=$?
  for pid in "$host_pid" "$hub_pid" "$model_pid"; do
    if [[ -n "$pid" ]]; then kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; fi
  done
  if (( status )); then
    for log in "$root/hub.log" "$root/host.log"; do
      if [[ -f "$log" ]]; then tail -30 "$log" >&2; fi
    done
  fi
  rm -rf "$root"
}
trap cleanup EXIT
export HOME="$root" HANDS_HOME="$root/hub"
export PATH="$HANDS_HOME/bin:$PATH"
# The cache is read, never fetched into: a model it lacks fails the hub's load.
export HF_HUB_CACHE="$cache/huggingface" HF_HUB_OFFLINE=1
mkdir -p "$HANDS_HOME/brain/cwd" "$HANDS_HOME/spool" "$root/scenarios"
python - "$cache" <<'PY'
import os
import sys
from pathlib import Path

from hands.brain.pinned import PIN

home, cache = Path(os.environ["HANDS_HOME"]), Path(sys.argv[1])
binary = PIN.claude(home / "brain")
binary.parent.mkdir(parents=True, exist_ok=True)
binary.symlink_to(PIN.claude(cache / "brain"))
(home / "whisper").symlink_to(cache / "whisper", target_is_directory=True)
PY
NLTK_DATA=${NLTK_DATA:-$(PYTHONPATH="$repo/tests" python -c 'import sys; from pathlib import Path; from sentences import PUNKT_TAB; print(PUNKT_TAB.data(Path(sys.argv[1]) / "nltk"))' "$cache")}
export NLTK_DATA
# Reproduce the independent-placement contract. Another process already owns the local spool.
exec 7>"$HANDS_HOME/spool/.hearing"
flock -n 7
hands install-fritter
printf '%s\n' '{"match":{"bodyContains":["lighthouse"]},"reply":{"kind":"message","content":[{"type":"text","text":"The lighthouse is ready."}],"stop_reason":"end_turn"}}' >"$root/scenarios/turn.json"
"$mock" serve --port 0 --scenarios "$root/scenarios" >"$root/endpoint" 2>"$root/model.log" &
model_pid=$!
for ((i=0; i<100; i++)); do
  if [[ -s "$root/endpoint" ]]; then break; fi
  kill -0 "$model_pid"
  sleep .1
done
port=$(jq -er '.port | select(type == "number" and . > 0)' "$root/endpoint")
export NODE_EXTRA_CA_CERTS
NODE_EXTRA_CA_CERTS=$(jq -er '.ca | select(type == "string" and length > 0)' "$root/endpoint")
export HTTP_PROXY="http://127.0.0.1:$port" HTTPS_PROXY="http://127.0.0.1:$port" NO_PROXY=localhost,127.0.0.1
export CLAUDE_CODE_DISABLE_OFFICIAL_MARKETPLACE_AUTOINSTALL=1
"$mock" login "$HANDS_HOME/brain" --trust "$HANDS_HOME/brain/cwd"
python -c 'import os; from pathlib import Path; from hands.brain.process import starting_settings; starting_settings(Path(os.environ["HANDS_HOME"]) / "brain")'
# The upstream model is the sole application substitution. Run the normal installed entry point.
python -c 'import os, sys; from hands.daemon import cli, run; run.UPSTREAM=os.environ["HTTPS_PROXY"]; sys.exit(cli.entry())' run >"$root/hub.log" 2>&1 &
hub_pid=$!
for ((i=0; i<600; i++)); do
  kill -0 "$hub_pid"
  if jq -e '.pipeline == "running"' "$HANDS_HOME/status.json" >/dev/null 2>&1; then break; fi
  sleep .25
done
jq -e '.pipeline == "running"' "$HANDS_HOME/status.json" >/dev/null
hands status
hands check
addr=https://127.0.0.1:47616
client=(curl --silent --show-error --max-time 10 --cacert "$HANDS_HOME/phone/own.crt")
status=$("${client[@]}" --output /dev/null --write-out '%{http_code}' "$addr/sessions/list")
[[ "$status" == 401 || "$status" == 403 ]]
token=$(cat "$HANDS_HOME/phone/token")
client+=(--header "Authorization: Bearer $token")
"${client[@]}" --fail "$addr/gallery/state" | jq -e '.shown.listening_modes == [] and .shown.listening_mode == null' >/dev/null
status=$("${client[@]}" --output /dev/null --write-out '%{http_code}' --json '{"listening_mode":"conversation"}' "$addr/gallery/listening-mode")
[[ "$status" == 409 ]]

peer="$root/peer"
mkdir "$peer"
hands enroll studio --hub 127.0.0.1:47617 >"$root/enrollment"
awk 'NR == 3 && NF {print; found=1} END {exit !found}' "$root/enrollment" | HANDS_HOME="$peer" hands join
HANDS_HOME="$peer" hands host >"$root/host.log" 2>&1 &
host_pid=$!
# This shell is the live parent a normal Claude Code hook records.
touch "$peer/project.jsonl"
jq -cn --arg cwd "$peer" '{session_id:"linux-proof",hook_event_name:"SessionStart",source:"startup",cwd:$cwd,transcript_path:($cwd+"/project.jsonl")}' |
  HANDS_HOME="$peer" /bin/sh "$hook" >/dev/null
for ((i=0; i<100; i++)); do
  kill -0 "$host_pid"
  "${client[@]}" --fail "$addr/sessions/list" >"$root/overview"
  if jq -e 'any(.shown.sessions[]; .ref == {"host":"studio","session_id":"linux-proof"} and .stale == false)' "$root/overview" >/dev/null; then
    echo "Installed headless hub served the enrolled host's live session."
    python "$repo/scripts/verify-hub-call.py"
    exit 0
  fi
  sleep .1
done
echo "The enrolled host's session did not reach the client." >&2
exit 1
