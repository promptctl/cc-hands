"""The hooks hands' Claude Code plugin installs, the script every one of them runs, and the one number every permission
time comes from.

    <hands python> -m hands.sessions.hookconfig plugin     # regenerates plugin/hooks/hooks.json and its script

It holds only the standard library and hands' data modules.
"""

import json
import re
import shlex
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from hands.sessions import spool
from hands.sessions.home import DEFAULT_HOME, HOME_VARIABLE, Home
from hands.sessions.payload import SESSION_ID_CHARACTERS
from hands.sessions.transcript import CUSTOM_TITLE_FIELD, CUSTOM_TITLE_RECORD

# [LAW:single-enforcer] Claude Code kills a PermissionRequest hook after this many seconds. The hooks below declare
# it. It is hands' own choice, a day, so that no answer by voice is ever hurried: hands puts no deadline of its own on a
# session's request, which waits on the user as its dialog on the screen does. Claude Code takes any positive number
# here, and omitted, its own default; a day is well inside the 2^31 ms a JS timer can hold.
PERMISSION_HOOK_TIMEOUT_SECONDS = 86400

# The brain's own dialog is on a terminal nobody sees, so a request of its own must be answered before Claude Code kills
# its hook, or its turn holds at that dialog for good: a deny sent this long before the kill still reaches Claude Code.
REPLY_MARGIN_SECONDS = 5
BRAIN_REPLY_BY_SECONDS = float(PERMISSION_HOOK_TIMEOUT_SECONDS - REPLY_MARGIN_SECONDS)

# How long a turn typed into the brain has to be taken: a cold start loads the MCP server before the input is read.
TAKE_SECONDS = 30.0
# How much longer Claude Code waits on one of the brain's hooks than hands gives itself to answer it: hands judges a
# hook late by its own clock, which starts after Claude Code's, so Claude Code's must run longer.
BRAIN_HOOK_MARGIN_SECONDS = 2.0
# [LAW:one-source-of-truth] the brain's own hooks, which hands answers in-process. Its prompt hook and its Stop's hold
# are what order the brain's turns (hands.brain.process.ClaudeTurns): a turn's id is heard before its first request
# leaves only while Claude Code waits on the prompt hook, and words queued behind a turn run after its telling only
# while the Stop is held. Each is bounded as a typed turn's take is, the Stop's hold too (hands.brain.process.model).
BRAIN_POST_TIMEOUT_SECONDS = TAKE_SECONDS + BRAIN_HOOK_MARGIN_SECONDS

# [LAW:one-source-of-truth] the script every hook of the plugin runs, relative to the plugin root, and its file
# beside hooks.json. Named by absolute path and run by the OS's own sh, so a hook needs nothing hands installs or runs:
# not hands on PATH, not its Python, not a daemon that answers.
HOOK_SCRIPT = "hooks/spool.sh"
# Where the plugin's hook file lives, relative to the plugin root; Claude Code loads it from there unasked.
HOOKS_FILE = "hooks/hooks.json"
# The plugin as Claude Code names it: its name in its .claude-plugin/plugin.json, at the marketplace's name in
# .claude-plugin/marketplace.json.
PLUGIN_ID = "hands@cc-hands"

# What every session is told as it starts. What a session says at the end of a turn is what hands hands its model to say
# aloud, and the session is the one that knows what its work was: "PR 68" means something to it and to nobody else.
OVERVIEW = (
    "The user may be away from the screen, and hands has the end of each of your turns said aloud to them. "
    "End every turn with a concise, speakable overview: what you did and where it stands, in a few plain sentences "
    "a person could say aloud, and any question you need answered."
)

# The hooks whose occurrences hands only passes on (hands.core.occurrences), as the user sets each to be said.
PASSED_ON = ("PermissionDenied", "SubagentStart", "SubagentStop", "TaskCompleted", "ConfigChange", "PreCompact")
SUBSCRIBED = (
    "SessionStart",
    "UserPromptSubmit",
    "Stop",
    "PermissionRequest",
    "PostToolUse",
    "PostToolUseFailure",
    "SessionEnd",
    *PASSED_ON,
    # Dispatched for every batch of lines Claude Code displays, always in the agent's path (Claude Code forces it to
    # run synchronously): the script appends and returns, a few milliseconds.
    "MessageDisplay",
)

# [LAW:dataflow-not-control-flow] what each hook declares beyond its command, as a table; the rest take Claude Code's defaults.
_DECLARED_TIMEOUTS: Mapping[str, int] = {"PermissionRequest": PERMISSION_HOOK_TIMEOUT_SECONDS}
# Run in the background, so they never hold the agent up: the tool hooks fire for every call, and are how hands learns
# that a tool it was asked about ran after all, its dialog answered at the keyboard; what is only passed on waits on
# nothing hands could say back.
_IN_BACKGROUND = frozenset({"PostToolUse", "PostToolUseFailure", *PASSED_ON})
# Claude Code's own internal agents (prompt suggestions, /btw) fire the subagent hooks under an empty agent type, which
# a matcher that matches no empty string keeps out: they are no subagent the session started.
_MATCHERS: Mapping[str, str] = {"SubagentStart": ".+", "SubagentStop": ".+"}


def plugin_hooks() -> dict[str, object]:
    """The plugin's hooks.json: every subscribed event runs the script."""
    # Exec form (`args` set): Claude Code spawns the OS's sh itself, with no shell between, so the script's parent is the
    # claude process whose pid it records, and nothing is looked up on PATH.
    command: dict[str, object] = {
        "type": "command",
        "command": "/bin/sh",
        "args": [f"${{CLAUDE_PLUGIN_ROOT}}/{HOOK_SCRIPT}"],
    }
    return {"hooks": {event: [{**_matched(event), "hooks": [{**command, **declared(event)}]}] for event in SUBSCRIBED}}


def _matched(event: str) -> dict[str, object]:
    matcher = _MATCHERS.get(event)
    return {} if matcher is None else {"matcher": matcher}


def rendered() -> str:
    """hooks.json's text, byte for byte as it is checked in."""
    return json.dumps(plugin_hooks(), indent=2) + "\n"


def declared(event: str) -> dict[str, object]:
    """What a hook declares beyond what runs it: how long Claude Code waits on it, and whether it runs in the background."""
    timeout = _DECLARED_TIMEOUTS.get(event)
    return {**({} if timeout is None else {"timeout": timeout}), **({"async": True} if event in _IN_BACKGROUND else {})}


def installed(home: Home) -> str:
    """Bind the app's hook to the home chosen at installation, even when the desktop is closed.
    The shell remains Claude's direct child so each permission and close have their original owner.
    """
    heading, body = script(home.spool.name, acceptance=_ACCEPTANCE).split("\n", 1)
    return f"""{heading}
{HOME_VARIABLE}={shlex.quote(str(home.root))}
if [ -L "${HOME_VARIABLE}" ] || [ ! -f {shlex.quote(str(home.application_marker))} ] || [ -L {shlex.quote(str(home.spool))} ]; then
    printf '%s' '{{"systemMessage":"Reopen Hands in Applications to repair the connection to this session."}}'
    exit 0
fi
{body}"""


# [LAW:one-source-of-truth] The brain and the app hook read the same four-line paste envelope.
PASTE = re.compile(r'\n\n<pasted_content id="(\w+)">\n(.*)</pasted_content id="\1">\n', re.DOTALL)



def kept(prompt: str) -> str:
    """A prompt as Claude Code keeps what was typed: out of a paste's tags, and without the whitespace Claude Code trims
    from what it takes: trailing from every prompt, leading too from one it queued (the brain's transcript 15192e41, 2026-10-19 05:29:11)."""
    paste = PASTE.fullmatch(prompt)
    return (prompt if paste is None else paste[2]).strip()


# Bind the guard to the current conversation, even across /clear in the same process.
# A submission can come from Claude itself. Pass only two digests to the local keyboard
# owner. The first matches literal input or an edit as the terminal drew it. The
# second matches what Claude keeps of a queued or pasted app prompt. Background
# notifications reach the spool as usual, but cannot confirm keyboard input.
_ACCEPTANCE = r"""
case $event in
    SessionStart) accepted=started ;;
    SessionEnd) accepted=ended ;;
    UserPromptSubmit) accepted=submitted ;;
    *) accepted= ;;
esac
if [ -n "$accepted" ] && [ -S "${FRITTER_SOCKET-}" ]; then
    digest=
    notification=false
    if [ "$accepted" = submitted ]; then
        digest=$(printf '%s' "$payload" | /usr/bin/plutil -extract prompt raw -n -o - - |
            /usr/bin/perl -CS -0777 -MDigest::SHA=sha256_hex -MEncode=encode -ne '
                print m{\A<task-notification>\s*<task-id>.*</task-notification>\s*\z}s ? "true:" : "false:";
                print sha256_hex(encode("UTF-8", $_)), ":";
                $_ = $2 if m{\A@paste@\z}s;
                s/\A\s+|\s+\z//g;
                print sha256_hex(encode("UTF-8", $_));
            ')
        notification=${digest%%:*}
        digest=${digest#*:}
        if [ -z "$notification" ]; then
            notification=false
        fi
    fi
    printf '{"pid":%s,"kind":"%s","session":"%s","digest":"%s","kept":"%s","notification":%s}\n' \
        "$PPID" "$accepted" "$session" "${digest%%:*}" "${digest#*:}" "$notification" |
        /usr/bin/nc -w 1 -U "$FRITTER_SOCKET" >/dev/null
fi
""".replace("@paste@", PASTE.pattern)


def script(spool_name: str = spool.SPOOL, *, acceptance: str = "") -> str:
    """The script every hook runs, byte for byte as it is checked in: what it writes is what hands.sessions.spool reads."""
    started = {"hookEventName": "SessionStart", "additionalContext": OVERVIEW}
    values = {
        "home_variable": HOME_VARIABLE,
        "default_home": DEFAULT_HOME,
        "session_id": SESSION_ID_CHARACTERS,
        "unnamed": spool.UNNAMED,
        "spool": spool_name,
        "acceptance": acceptance,
        "events": spool.EVENTS,
        "replies": spool.REPLIES,
        "title": spool.TITLE,
        "staged": spool.STAGED,
        "taking": spool.TAKING,
        "hearing": spool.HEARING,
        "asking": spool.ASKING,
        "pid": spool.PID,
        "fritter": spool.FRITTER,
        "reply": spool.REPLY,
        "title_taken": spool.TITLE_TAKEN,
        "given": spool.GIVEN,
        "renamed": spool.RENAMED,
        "unreadable": spool.UNREADABLE,
        "through": spool.THROUGH,
        "custom_title": CUSTOM_TITLE_RECORD.decode(),
        "custom_title_field": CUSTOM_TITLE_FIELD,
        "hook": spool.HOOK,
        "unheard": spool.UNHEARD,
        "started": shlex.quote(json.dumps(started, separators=(",", ":"))),
        "days": spool.KEPT_DAYS,
    }
    return _rendered(_SCRIPT, values)


# [LAW:one-source-of-truth] every name the script and its reader share comes from hands.sessions.spool, and every rule
# of hands' own it follows from where hands keeps it: each `@name@` is filled from `script`, and sh never writes an @.
_SCRIPT = r"""#!/bin/sh
# Generated by hands.sessions.hookconfig (`python -m hands.sessions.hookconfig plugin`): change it there.
#
# Every hook of hands' plugin runs this, on nothing but the OS: hands need not be on PATH, running, or answering. It
# appends the hook's event to its session's file in hands' spool, which hands reads whenever it runs, and returns. Only
# a PermissionRequest waits, on a FIFO hands answers through, and only while a hands hears the spool; Claude Code shows
# its dialog meanwhile, so a hands that never answers costs the session nothing.
#
# [LAW:no-silent-failure] exception: its stderr carries nothing, since a hook's stderr is a notice the user sees and
# hands' state is no business of the session's. What it can see go wrong while it can still write is in its record (no
# FIFO, a name held back unread); a record it could not write whole is one bad line, which the spool's reader reports. A
# record it could not write at all is the hook's own failure, not hands': the session is told so where its user reads
# what a hook says, as it starts, at each prompt, and at a permission dialog hands cannot ask.
exec 2>/dev/null
umask 077
home=${@home_variable@:-$HOME/@default_home@}
# A leading ~ alone, or before a slash, is the user's home, as hands reads it (hands.sessions.home.default_home); hands
# refuses any other ~ and a relative home, which a hook, run in its session's directory, would take for another home in
# every project: so the script spools nothing there.
case $home in "~") home=$HOME ;; "~/"*) home=$HOME/${home#"~/"} ;; esac
case $home in /*) ;; *) exit 0 ;; esac
spool=$home/@spool@
# Capture this process's existing session incarnations before reading the hook payload. An old End can
# finish receiving its input after a new Start, but it still belongs to the session that invoked it.
owners=$(
    for owner in "$spool"/.*."$PPID".naming; do
        [ -f "$owner" ] || continue
        if IFS= read -r token <"$owner"; then printf '%s:%s\n' "${owner##*/}" "$token"; fi
    done
)
# The whole payload is read before anything is written, so a stdin cut off midway never leaves half an event.
payload=$(cat)
# Claude Code writes the hook's own fields before its input, and a name inside a string has its quotes escaped, so the
# first of each name is the hook's own.
rest=${payload#*\"session_id\":\"}
session=${rest%%\"*}
# The file is named for the session, and an id holding anything else could name a path outside the spool: such a
# hook's record goes where no session's can, and hands reports it as naming no session.
case $session in ''|*[!@session_id@]*) session=@unnamed@ ;; esac
rest=${payload#*\"hook_event_name\":\"}
event=${rest%%\"*}@acceptance@
[ -d "$spool" ] || mkdir -p "$spool"
events=$spool/$session@events@
offer=

# A resumed or replaced process gets a new naming incarnation even when its session id and PID are reused.
# Compaction in the same process preserves its staged title. A first live Stop can enroll an already-running session.
marker=$spool/.$session.$PPID.naming
# All names here have only the validated session id, PID and alphanumeric incarnation.
before=
key=${marker##*/}:
while IFS= read -r entry; do
    case $entry in "$key"*) before=${entry#"$key"}; break ;; esac
done <<OWNERS
$owners
OWNERS
current=
if [ -f "$marker" ]; then IFS= read -r current <"$marker"; fi
incarnation=$before
rotate=
if [ "$current" = "$before" ]; then
    case $event in
    SessionStart)
        case $payload in *'"source":"compact"'*) ;; *) rotate=yes ;; esac ;;
    esac
    case $event in
    SessionStart|Stop)
        if [ -n "$rotate" ] || [ ! -f "$marker" ]; then
            if tmp=$(mktemp "$spool/.naming.XXXXXXXX"); then
                printf '%s\n' "${tmp##*.}" >"$tmp"
                if [ -n "$rotate" ]; then mv "$tmp" "$marker"; else ln "$tmp" "$marker"; fi
                rm -f "$tmp"
                IFS= read -r incarnation <"$marker"
            fi
        fi ;;
    esac
elif [ "$event" != SessionEnd ]; then
    incarnation=
fi
case $incarnation in ''|*[!A-Za-z0-9]*) incarnation= ;; esac
guarded=$spool/$session.$PPID.$incarnation@title@
ended=$spool/.$session.$PPID.$incarnation.ended
if [ -n "$incarnation" ]; then
    if [ "$event" = SessionEnd ]; then : >"$ended"; fi
    if [ ! -f "$ended" ]; then offer=$guarded; fi
fi
# Capture the original file and offset without scanning the transcript in the calling session.
# Record them together so a queued Stop can never adopt a /rename written after it.
at_stop=
if [ "$event" = Stop ] && [ -n "$incarnation" ] && [ ! -f "$ended" ]; then
    rest=${payload#*\"transcript_path\":\"}
    transcript=${rest%%\"*}
    if [ -f "$transcript" ]; then
        observed=$(stat -f '%d:%i:%z' "$transcript" 2>/dev/null) || observed=$(stat -c '%d:%i:%s' "$transcript")
        case $observed in
            ''|*[!0-9:]*) ;;
            *:*:*) at_stop="\"at_stop\":{\"file_id\":\"${observed%:*}\",\"size\":${observed##*:}}," ;;
        esac
    fi
fi

# One record, appended whole: staged with a newline either side, then copied under an exclusive lock on the file, so
# two hooks' writes never interleave (sh and cat write 4 KB at a time). The newline before it ends any line a killed
# hook left torn. Staged in the spool itself: removing it after the append is the change that wakes hands, and a hook
# killed after its append removes it all the same. Its status is the append's.
staged=$spool/.$$@staged@
# A name taken for this prompt and not yet recorded is left again for the next, unless hands has left a newer one.
taking=$spool/.$$@taking@
leave_name() {
	mv -n "$taking" "$offer"
	rm -f "$taking"
}
trap 'rm -f "$staged"; leave_name; exit 0' TERM INT HUP
# Both helpers take the same BSD-style advisory locks as the spool reader. A busy hearing lock reports 75.
if [ -x /usr/bin/lockf ]; then
	lock_events() { /usr/bin/lockf -k "$events" cat "$staged"; }
	check_hearing() { /usr/bin/lockf -k "$spool/@asking@" /usr/bin/lockf -k -t 0 "$spool/@hearing@" true; }
else
	lock_events() { flock "$events" cat "$staged"; }
	check_hearing() { flock "$spool/@asking@" flock -n -E 75 "$spool/@hearing@" true; }
fi
append() {
	printf '\n%s\n' "$1" >"$staged" && lock_events >>"$events"
	appended=$?
	rm -f "$staged"
	return $appended
}

# The address of the fritter wrapping this session, which only its environment names, as a JSON string. One that would
# need more than a backslash or a quote escaped names no socket anyone made.
fritter=null
case ${FRITTER_SOCKET-} in
''|*[![:print:]]*) ;;
*[\\\"]*) fritter=\"$(printf '%s' "$FRITTER_SOCKET" | sed 's/[\\"]/\\&/g')\" ;;
*) fritter=\"$FRITTER_SOCKET\" ;;
esac
reply=null
taken=null
given=
case $event in
UserPromptSubmit)
	# A name hands left for the session's next prompt, taken by moving it, so it is given once. Held back where the
	# newest title the transcript names past where it was read as the name was decided is another than the one held
	# then: the user's /rename, which outranks the older decision. Claude Code writes a session's title again as it goes
	# on, so a title record alone is no rename. Held back too where the transcript cannot be read to say. What came of
	# it, and why, is in the record.
	if [ -n "$offer" ] && mv "$offer" "$taking"; then
		{ IFS= read -r since; IFS= read -r against; IFS= read -r offered; IFS= read -r decision; IFS= read -r file_id; } <"$taking"
		rest=${payload#*\"transcript_path\":\"}
		transcript=${rest%%\"*}
		proof=
        case $decision in ''|*[!A-Za-z0-9]*) ;; *) proof=",\"decision\":\"$decision\"" ;; esac
        same=yes
        if [ "$offer" = "$guarded" ]; then
            same=
            actual=$(stat -f '%d:%i' "$transcript" 2>/dev/null) || actual=$(stat -c '%d:%i' "$transcript")
            if [ -n "$proof" ] && [ -n "$file_id" ] && [ "$file_id" = "$actual" ]; then same=yes; fi
        fi
        taken="{\"@unreadable@\":$offered,\"@through@\":null$proof}"
		# A count that is no number, which only a hands that is wrong leaves, would stop sh at its arithmetic.
		case $since in
		''|*[!0-9]*) ;;
		*)
			taken="{\"@unreadable@\":$offered,\"@through@\":$since$proof}"
			if [ -n "$same" ] && [ -f "$transcript" ] && [ -r "$transcript" ] && [ $(($(wc -c <"$transcript"))) -ge "$since" ]; then
				# Claude Code writes each title record as a line of its own that begins so; its title, as the JSON string
				# it wrote, is compared as it stands with the one hands held.
				latest=$(tail -c +$((since + 1)) "$transcript" | grep '^{@custom_title@' | tail -n 1)
				held=$(printf '%s' "$latest" | sed -nE 's/^.*"@custom_title_field@":("([^"\\]|\\.)*").*$/\1/p')
				# A title record whose title cannot be read, torn or no string, says nothing either way: unreadable.
				if [ -z "$latest" ] || [ "$held" = "$against" ]; then
					taken="{\"@given@\":$offered,\"@through@\":$since$proof}"
					given=$offered
				elif [ -n "$held" ]; then
					taken="{\"@renamed@\":$offered,\"@through@\":$since$proof}"
				fi
			fi
			;;
		esac
	fi
	;;
PermissionRequest)
	# Waited on only while a hands hears the spool, which holds the lock on its hearing file for as long as it does: a
	# lock that cannot be taken at once is held. With none hearing, nothing would answer, and its dialog alone does.
	# Hooks ask one at a time, each under the asking lock, under which hands takes the hearing lock too: so the hearing
	# lock held as a hook asks is a hands', never another hook's asking.
	check_hearing
	if [ $? -eq 75 ]; then
		# Opened read and write before the request is written: hands never finds it without its reader, and the open
		# waits for no writer. A hook killed while it waits, at an Esc, or as the session exits, says so.
		answers=$spool/$session.$$@replies@
		if mkfifo "$answers" && exec 3<>"$answers"; then
			reply=\"${answers##*/}\"
			trap 'append "{\"@unheard@\":$reply}"; rm -f "$answers"; exit 0' TERM INT HUP
		fi
	fi
	;;
esac
# The claude process is this script's parent: Claude Code spawns sh itself.
scope=
# A hook delayed across rotation is recorded against its original owner, even when it could take no title.
if [ "$current" != "$before" ]; then
    case $before in *[!A-Za-z0-9]*) incarnation= ;; *) incarnation=$before ;; esac
fi
[ -z "$incarnation" ] && [ "$event" != Stop ] && [ "$current" = "$before" ] || scope="\"incarnation\":\"$incarnation\","
append "{${scope}${at_stop}\"@pid@\":$PPID,\"@fritter@\":$fritter,\"@reply@\":$reply,\"@title_taken@\":$taken,\"@hook@\":$payload}"
recorded=$?
told=
if [ $recorded -eq 0 ]; then
	rm -f "$taking"
else
	# A name hands never heard was given is not given: it is left for the next prompt, as a killed hook leaves it.
	leave_name
	given=
	where=$(printf '%s' "$spool" | tr -d '[:cntrl:]' | sed 's/[\\"]/\\&/g')
	told="\"systemMessage\":\"hands cannot hear this session: its hooks cannot write to $where\""
fi

case $event in
SessionStart)
	printf '{"hookSpecificOutput":%s%s}' @started@ "${told:+,$told}"
	# Every file @days@ days unwritten goes, read by hands or not, so a machine where hands never runs keeps no session's
	# events past a week of its going quiet (hands.sessions.spool.KEPT_DAYS); but the files a hands locks as it hears,
	# which it may hold longer.
	# A live process can remain idle for weeks. Its title, incarnation and end marker outlive the sweep.
    find "$spool" -mindepth 1 -mtime +@days@ \( -name '.*.naming' -o -name '.*.ended' -o -name '*.*.*@title@' \) -exec sh -c '
        for file do
            base=${file##*/}; base=${base#.}; tail=${base#*.}; pid=${tail%%.*}
            case $pid in ""|*[!0-9]*) ;; *) if kill -0 "$pid" 2>/dev/null; then continue; fi ;; esac
            rm -f "$file"
        done' sh {} +
    find "$spool" -mindepth 1 ! -name @hearing@ ! -name @asking@ ! -name '.*.naming' ! -name '.*.ended' ! -name '*.*.*@title@' -mtime +@days@ -delete
	;;
UserPromptSubmit)
	if [ -n "$told" ]; then
		printf '{%s}' "$told"
	elif [ -n "$given" ]; then
		printf '%s' "$given"
	fi
	;;
PermissionRequest)
	# hands' answer, or an empty line, which leaves the question to the dialog; nothing, where its request is not in the
	# spool for hands to answer.
	[ -z "$told" ] || printf '{%s}' "$told"
	if [ "$reply" != null ]; then
		if [ $recorded -eq 0 ]; then
			IFS= read -r answer <&3
			printf '%s' "$answer"
		fi
		rm -f "$answers"
	fi
	;;
esac
exit 0
"""


def _rendered(template: str, values: Mapping[str, object]) -> str:
    rendered = template
    for name, value in values.items():
        rendered = rendered.replace(f"@{name}@", str(value))
    # [LAW:no-silent-failure] a name the template holds that nothing fills would be written into the script as is.
    if unfilled := re.findall(r"@\w+@", rendered):
        raise KeyError(f"the hook script's template names what nothing fills: {unfilled}")
    return rendered


@dataclass(frozen=True)
class Http:
    """A hook Claude Code posts to hands itself, waiting on it `timeout` seconds."""

    timeout: float


@dataclass(frozen=True)
class Relayed:
    """A hook Claude Code runs only as a command ("HTTP hooks are not supported for SessionStart"): curl posts its
    payload to hands, and prints hands' answer as the hook's output, within `timeout` seconds."""

    timeout: float


# [LAW:one-source-of-truth] the brain's hooks, each posted to the listener at its own path. None runs in the background:
# hands answers each, and Claude Code goes on only once it has. Its prompt hook and its Stop's hold order the brain's
# turns (hands.brain.process.ClaudeTurns), and so does its end: Claude Code runs the start of the session a /clear or a
# /resume enters only once the end of the one it left is answered, so the end is heard under the session it ends.
BRAIN_HOOKS: Mapping[str, Http | Relayed] = {
    "SessionStart": Relayed(BRAIN_POST_TIMEOUT_SECONDS),
    "UserPromptSubmit": Http(BRAIN_POST_TIMEOUT_SECONDS),
    "Stop": Http(BRAIN_POST_TIMEOUT_SECONDS),
    "StopFailure": Http(BRAIN_POST_TIMEOUT_SECONDS),
    "PermissionRequest": Http(PERMISSION_HOOK_TIMEOUT_SECONDS),
    # Declined as it comes (hands.brain.process.DECLINED).
    "Elicitation": Http(BRAIN_POST_TIMEOUT_SECONDS),
    "SessionEnd": Http(BRAIN_POST_TIMEOUT_SECONDS),
}


# [LAW:one-source-of-truth] the path of the brain's hook of an event on its hook listener: the route the listener
# answers (hands.brain.hooklistener), which reads the event as HOOK_EVENT, and the path each hook posts to, filled in by
# `hook_url`.
HOOK_EVENT = "event"
HOOK_PATH = f"/{{{HOOK_EVENT}}}"


def hook_url(listener: str, event: str) -> str:
    """Where the brain's hook of `event` posts, on its hook listener at `listener`: the path of its event."""
    return listener + HOOK_PATH.format_map({HOOK_EVENT: event})


def brain_hook(event: str, listener: str) -> dict[str, object]:
    """One of the brain's hooks as its --settings declare it, posted to `listener` at its URL (`hook_url`)."""
    url = hook_url(listener, event)
    match BRAIN_HOOKS[event]:
        case Http(timeout=timeout):
            return {"type": "http", "url": url, "timeout": timeout}
        case Relayed(timeout=timeout):
            return relayed(url, timeout)


def relayed(url: str, timeout: float) -> dict[str, object]:
    """A command hook that posts its payload to `url` and prints the answer as its output, failing loudly, with its reply
    shown, on any answer but a success. Exec form (`args` set), so no shell stands between."""
    return {
        "type": "command",
        "command": "curl",
        "args": [
            "-sS",
            "--fail-with-body",
            "--max-time",
            f"{timeout:g}",
            "-H",
            "Content-Type: application/json",
            "--data-binary",
            "@-",
            url,
        ],
        "timeout": timeout,
    }


def main(argv: list[str]) -> None:
    """Write hooks.json and the script into the plugin directory argv names."""
    [_, plugin] = argv
    root = Path(plugin)
    _ = (root / HOOKS_FILE).write_text(rendered())
    _ = (root / HOOK_SCRIPT).write_text(script())


if __name__ == "__main__":
    main(sys.argv)
