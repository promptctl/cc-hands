"""`hands`: run the daemon, ask whether it is up, show it in the menu bar and a tmux status line, follow what it did."""

import argparse
import asyncio
import fcntl
import os
import platform
import signal
import socket
import struct
import sys
import tempfile
import threading
from collections.abc import Callable, Coroutine, Generator, Mapping, Sequence
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from functools import partial
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TextIO, cast

from loguru import logger

from hands.brain import configdir, pinned
from hands.brain.handover import Carried, HandedIn, Handing, start_facts
from hands.brain.hooklistener import Listen, listen_on_loopback
from hands.clock import Clock
from hands.core.tmux import Keyboard
from hands.daemon import exits, indicator, preflight, readiness, update, watchdog
from hands.daemon.config import OwnModel, Settings, edited, load
from hands.daemon.handover import (
    BRAIN_HANDOVER,
    LISTENING_MODE,
    Handover,
    arguments,
    brain_of,
    handed_over,
    kept,
    starts_at,
    taken,
    written,
)
from hands.daemon.indicatorprocess import Indicators, SpawnedIndicators
from hands.daemon.restart import LOOK_SECONDS, NotBack, NotRunning, Outcome, Restarted, detach, restart, said
from hands.daemon.sharedmemory import Descriptor, parsed
from hands.daemon.starting import (
    LAST_BEAT,
    STOP_SIGNALS,
    CannotStart,
    Ended,
    Ending,
    Failed,
    Failing,
    ParentGone,
    Remedy,
    SettingsEdited,
    Signalled,
    Start,
    Stop,
    execv,
    invocation,
    refuse,
    start,
)
from hands.sessions import audit, backlog, filing, grouping, heartbeat, panes, recall, tmux, wide, wrapper
from hands.sessions.bound import PortBusy
from hands.sessions.child import Children, ChildrenOn, Probes, SpawnedChildren
from hands.sessions.home import Home, default_home
from hands.sessions.otlp import Exports, exporting
from hands.sessions.payload import Rejected
from hands.sessions.processes import Pid, Processes, parse_pid
from hands.sessions.pseudoterminal import PseudoterminalsOn, SpawnedPseudoterminals
from hands.sessions.terminals import InspectPrompt, Terminals, TerminalsOn
from hands.tasks import cancel_and_wait
from hands.threads import off_loop
from hands.visible import VISIBLE
from hands.voice import summarising
from hands.voice.listening import (
    LISTENING_MODES,
    Driving,
    Listened,
    Listening,
    ListeningMode,
    ListeningModes,
    parse_listening_mode,
)
from hands.voice.offeredmodels import OfferedModel, parse_model
from hands.voice.portaudio import Listed, Lists, default_input, default_output, listing
from hands.voice.talkkey import DeskAudio
from hands.voice.wakeword import Unheard

if TYPE_CHECKING:
    from loguru import Message, Record

    from hands.brain.process import BrainStart, Method

# loguru's default line, with the message in its visible form.
LINE = (
    "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | <level>{level: <8}</level> | "
    "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{extra[shown]}</level>\n{exception}"
)


def terminal_line(record: "Record") -> str:
    """LINE, with this record's message made visible: loguru's way to give a format a field of its own is extra."""
    record["extra"]["shown"] = record["message"].translate(VISIBLE)
    return LINE


def on_terminal(record: "Record") -> bool:
    """[LAW:single-enforcer] which records the terminal shows: hands' own from INFO, every library's only from WARNING."""
    name = record["name"] or ""
    floor = "INFO" if name == "hands" or name.startswith("hands.") else "WARNING"
    return record["level"].no >= logger.level(floor).no


def to_terminal(stream: TextIO) -> tuple[int, int]:
    """[LAW:single-enforcer] the one terminal sink: the records on_terminal admits, nothing in them read by the terminal
    as a control. Its two loguru sinks, each admitting the records the other does not.

    A record with no exception is written as loguru colours it. One with an exception is written whole with every
    control made visible, so it is not coloured: loguru fills `{exception}` after the format runs, with the exception's
    own text among its colours, and only the written line holds both, where they cannot be told apart. Its backtrace
    and its diagnosis are loguru's own.
    """

    def traced(message: "Message") -> None:
        stream.write(message.translate(VISIBLE))
        stream.flush()

    # Routed by filter, not format: a sink's filter is the one thing loguru asks before it formats a record, its
    # exception included, and the one thing it asks of a raw record too.
    lines = logger.add(
        stream, filter=lambda record: on_terminal(record) and not record["exception"], format=terminal_line
    )
    traces = logger.add(
        traced,
        filter=lambda record: on_terminal(record) and bool(record["exception"]),
        format=terminal_line,
        colorize=False,
    )
    return lines, traces


@contextmanager
def logging_to(clock: Clock, home: Home) -> Generator[audit.AuditLog]:
    """[LAW:single-enforcer] the one logging setup of every hands process: the terminal, and `home`'s audit log beside it
    keeping every warning and error the terminal shows, for as long as it is held; the audit log.

    [LAW:no-ambient-temporal-coupling] the terminal comes first, so what opening the log warns of is shown; and it lets
    go of exactly the sinks it added, and of no other: what logs after it is as before it, whatever ran first. loguru's
    own default sink is `entry`'s to let go of, once a process.
    """
    added = list(to_terminal(sys.stderr))
    try:
        audit_log = audit_log_of(clock, home)
        added.append(audit.logged_to(audit_log.record, on_terminal))
        yield audit_log
    finally:
        for sink in added:
            logger.remove(sink)


def told_on_terminal(record: audit.Record) -> audit.Record:
    """`record`, and each unit of work it records that said it failed, rather than raised, also said on the terminal, by
    its name and its error; and each pass over a tracked backlog told there, by what it summarised.

    [LAW:nothing-unseen] the one layer every event of a run passes through: a failure a unit reports on its event, rather
    than logs, still reaches the terminal its run is read on, as a logged error does. A unit that failed by raising has a
    stacktrace, and [LAW:one-source-of-truth] is said by what catches the exception, once, never again by each unit it passed.
    A backlog pass's line is read off its event alone, so the two can never disagree.
    """

    def both(entry: audit.Entry) -> None:
        record(entry)
        match entry:
            case wide.WideEvent(outcome="failed", stacktrace=(), event=event, error=error):
                # A part timed elsewhere, as a tool call whose result was an error, can fail with no error to say.
                audit.said(f"{event} failed" if error is None else f"{event} failed: {error}")
            case _:
                pass
        match entry:
            # Only a pass that finished counting a tracked backlog says where its overview stands: one that raised, was
            # cut short by a stopping daemon, or found no backlog has no line, by its shape.
            case wide.WideEvent(event=summarising.BACKLOG_PASS, facts={"overview": str()}):
                audit.told(summarising.told(entry))
            case _:
                pass

    return both


def open_portaudio() -> Lists:
    """PortAudio, started. Imported here so that no other command loads PyAudio."""
    import pyaudio

    return cast(Lists, pyaudio.PyAudio())


def list_devices(portaudio: Callable[[], Lists]) -> exits.Exit:
    """Print the devices config.toml's input_device and output_device can name: those PortAudio lists that can be heard on, then those that can be played on."""
    try:
        py_audio = portaudio()
    except (ImportError, OSError) as error:
        # ImportError: PyAudio's library is not there; OSError: PortAudio is there and would not start.
        return refused(
            "hands",
            1,
            f"PyAudio cannot load PortAudio ({error}), so hands cannot list the audio devices: `brew install portaudio`, with Homebrew from https://brew.sh",
        )
    try:
        heard = listing(py_audio, "maxInputChannels", default_input(py_audio))
        played = listing(py_audio, "maxOutputChannels", default_output(py_audio))
    finally:
        py_audio.terminate()
    wide.annotate(inputs=len(heard), outputs=len(played))
    print("\n".join(["To hear on:", *device_lines(heard), "To play on:", *device_lines(played)]))
    return 0


def device_lines(devices: Sequence[Listed]) -> list[str]:
    return [f"  {device.name}{' (default)' if device.default else ''}" for device in devices] or ["  none"]


def show_phone(children: Children, home: Home) -> exits.Exit:
    """Print every address the phone's page opens at, and the first as a QR code a phone's camera opens."""
    import segno

    from hands.voice.phoneaddress import Untailed, lan_addresses, page_urls, phone_token, tailnet_name
    from hands.voice.wifi import SAME_WIFI, Unavailable, current

    if home.application:
        from hands.voice.pairing import Invitation, Paired

        try:
            token = phone_token(children.clock, home)
            checking: Coroutine[object, object, Invitation | Paired | None] = current(home, token)
            invitation = asyncio.run(checking)
        except (Rejected, Unavailable) as error:
            return refused("hands", 1, str(error))
        if not isinstance(invitation, Invitation):
            print("A phone is paired. Choose Connect phone in the hand menu to disconnect and get a new code.")
            return 0
        segno.make(invitation.link).terminal(compact=True)
        print("\n".join(invitation.links))
        print(f"Scan once before {invitation.expires.astimezone():%X}.")
        print(f"Keep the code and link private. Anyone with the link can talk to your sessions. {SAME_WIFI}")
        return 0
    # The name alone: the certificate is the daemon's to ask Tailscale for, as it serves the page.
    name = asyncio.run(tailnet_name(children))
    match name:
        case Untailed(reason=reason):
            wide.annotate(untailed=reason)
            print(f"hands: no tailnet address, since {reason}; the LAN's alone:", file=sys.stderr)
        case str():
            pass
    try:
        token = phone_token(children.clock, home)
    except Rejected as error:
        wide.annotate(phone_token=str(error))
        return refused("hands", 1, str(error))
    urls = page_urls(name, lan_addresses(), token)
    wide.annotate(addresses=len(urls))
    if not urls:
        return refused("hands", 1, "this machine has no address a phone can reach.")
    segno.make(urls[0]).terminal(compact=True)
    print("\n".join(urls))
    print(
        "The page is served while `hands run` is up. Anyone with one of these addresses can talk to hands: keep them to yourself."
    )
    return 0


def spawned_children(
    clock: Clock, emit: Callable[[wide.WideEvent], None], *, probes: Probes | None = None
) -> SpawnedChildren:
    """The process adapter at the root, also used for supervised children that outlive a single command."""
    return SpawnedChildren(clock, emit, probes)


def spawned_pseudoterminals(clock: Clock, emit: Callable[[wide.WideEvent], None]) -> SpawnedPseudoterminals:
    """The pseudo-terminals hands runs a program on, each on a process SpawnedChildren starts, on the unit's clock and
    with its events leaving through the unit's emit."""
    return SpawnedPseudoterminals(spawned_children(clock, emit))


@dataclass(frozen=True)
class Parties:
    """[LAW:effects-at-boundaries] what every command reaches the world through, bound once by `entry`: the processes it
    reads and signals, what shows a run's indicator, the Mac whose Claude Code policy the brain runs under, what makes
    the children each command runs, what makes the pseudo-terminals a command runs a program on, what the brain's
    hooks are heard through, and the countdown a run's watchdog ends it on.

    [LAW:locality-or-seam] handed down whole, so a party the root gains is a field here and its binding in `parties_on`,
    and only what reaches it changes."""

    processes: Processes
    indicators: Indicators
    machine: configdir.Machine
    children_on: ChildrenOn
    pseudoterminals_on: PseudoterminalsOn
    terminals_on: TerminalsOn
    inspect_prompt: InspectPrompt
    listen: Listen
    watchdog_timer: watchdog.WatchdogTimer
    probes: Probes | None = None


def parties_on(machine: configdir.Machine, probes: Probes | None = None) -> Parties:
    """[LAW:one-source-of-truth] the real parties, on this Mac's processes, with the brain under `machine`'s policy: what
    `entry` binds."""
    if sys.platform == "linux":
        from hands.sessions.procfs import LinuxProcesses

        processes: Processes = LinuxProcesses()
    else:
        from hands.sessions.kernel import KERNEL

        processes = KERNEL
    from hands.sessions.typing import FritterSockets

    return Parties(
        processes=processes,
        indicators=SpawnedIndicators(),
        machine=machine,
        children_on=partial(spawned_children, probes=probes),
        probes=probes,
        pseudoterminals_on=spawned_pseudoterminals,
        terminals_on=tmux.found_in,
        inspect_prompt=FritterSockets(answer=0.5).inspect,
        listen=listen_on_loopback,
        watchdog_timer=watchdog.Faulthandler(),
    )


def entry(application: Home | None = None) -> int:
    """The `hands` script: loguru's default sink, DEBUG on stderr, let go of once as the process starts, so what it prints
    is the terminal's that `logging_to` sets up; then the command its arguments name."""
    logger.remove(0)
    # [LAW:effects-at-boundaries] the process's arguments, the machine's clock every command is handed, the pin of the
    # Claude Code its brain runs, where `hands install-brain` fetches that pin's builds from, and the parties every command
    # reaches the world through, each bound here for every command. The clock is imported here, where the process starts,
    # so no importer of cli reaches it by another name.
    from hands.clock import SYSTEM

    return main(
        sys.argv[1:],
        SYSTEM,
        pinned.PIN,
        pinned.RELEASE,
        parties=parties_on(configdir.this_machine(), Probes() if application else None),
        application=application,
    )


def brain_start(parties: Parties) -> "BrainStart":
    """[LAW:one-source-of-truth] the brain's start, as every run binds it: on the children, pseudo-terminals and tmux servers
    `parties` make for it, on the clock and record of the unit that starts it, and on their processes and hook listener."""
    # Imported here, so that `hands status` answers without loading Pipecat.
    from hands.brain import process

    return partial(
        process.start,
        children_on=parties.children_on,
        pseudoterminals_on=parties.pseudoterminals_on,
        terminals_on=parties.terminals_on,
        processes=parties.processes,
        listen=parties.listen,
    )


# [LAW:effects-at-boundaries] the arguments, clock, pin, release source and parties a command runs on are its caller's to
# name: the process's root binds each.
def main(
    argv: Sequence[str],
    clock: Clock,
    pin: pinned.Pin,
    release: pinned.Source,
    *,
    parties: Parties,
    application: Home | None = None,
) -> int:
    parser = argparse.ArgumentParser(prog="hands")
    parser.add_argument(
        "--version",
        action="version",
        version=f"hands {version('hands')}",
        help="print the version of hands installed, which is its release's tag, and exit",
    )
    parser.add_argument(
        "--home", type=Path, help="where the socket, sessions, and heartbeat live (default: HANDS_HOME, or ~/.hands)"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    running = commands.add_parser("run", help="run the daemon in this terminal, with its menu-bar indicator beside it")
    running.add_argument("--app-parent", type=int, help=argparse.SUPPRESS)
    running.add_argument(
        "--restarted",
        type=indicator_pid,
        metavar="INDICATOR_PID",
        help="this run is a restart, which only hands passes: it is no crash, and the menu-bar indicator INDICATOR_PID the run before showed is ended for one this run starts",
    )
    running.add_argument(
        LISTENING_MODE,
        type=listening_mode_flag,
        metavar="{" + ",".join(LISTENING_MODES) + "}",
        help="the listening mode the desk is in as a restart starts, which only hands passes, beside --restarted: the one the run before's desk was in; a start that is no restart starts with listening off",
    )
    running.add_argument(
        BRAIN_HANDOVER,
        type=descriptor_flag,
        metavar="DESCRIPTOR",
        help="the shared memory holding the brain's newest main turn and login, which only hands passes, beside --restarted: the run before's, which this run's side questions fork from until the brain sends one",
    )
    # [LAW:no-mode-explosion] exception: a hands from before the listening mode had its name restarts into this one with
    # --level, and "engaged" for conversation. promptctl-voice-oalb.5p3 deletes this flag.
    running.add_argument("--level", type=older_level_flag, dest="listening_mode", help=argparse.SUPPRESS)
    running.add_argument(
        "--model",
        help="the model to run on in place of the one config.toml names, kept across every restart of this run; a model chosen by voice is refused while it holds",
    )
    hosting = commands.add_parser(
        "host",
        help="run this host's agent in this terminal: it takes this host's sessions' hooks, as `hands run` does, and reports how each session stands to the hub it joined (`hands join`), until Ctrl-C; exits 0 when it was stopped, 1 when it could not start",
    )
    hosting.add_argument("--restarted", action="store_true", help="this agent is a restart, which only hands passes")
    enrolling = commands.add_parser(
        "enroll",
        help="on the hub: admit the host NAME, and print the code it joins with, which carries the token it is admitted on and the certificate this hub is known by; exits 1 when NAME is enrolled already, or is this hub's own",
    )
    enrolling.add_argument("name", help="the host's name, one DNS label, as the hub will know it")
    enrolling.add_argument(
        "--hub", help="host[:port] the host reaches this hub at (default: this machine's hostname, port 47617)"
    )
    unenrolling = commands.add_parser(
        "unenroll",
        help="on the hub: end the host NAME's access; a hub that is running closes its connection within seconds; exits 1 when NAME is not enrolled",
    )
    unenrolling.add_argument("name", help="the host's name, as it was enrolled")
    commands.add_parser(
        "join",
        help="on a session host: join the hub whose code `hands enroll` printed there, read from this terminal or a pipe, never an argument; exits 1 when it is no join code",
    )
    commands.add_parser("status", help="say whether the daemon is up, from its heartbeat; exits 0 only when it is")
    checking = commands.add_parser(
        "check",
        help="list each step of the README's install, ✓ done, ✗ missing with the command that fixes it, or ? when it could not be looked at: Claude Code, PortAudio, `hands` on PATH, the claude shim on PATH, the plugin, the brain's login, this terminal's Input Monitoring grant, hands running, and the running sessions; exits 0 only when every step is done, 1 when one is missing, 2 when one could not be looked at",
    )
    checking.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="say each step in full beneath its line, every running session among them",
    )
    showing = commands.add_parser(
        "indicator",
        help="show the daemon's verdict in the menu bar, posting a notification when it turns to a light other than up that it was not showing, until whatever started it exits (`hands run` starts one)",
    )
    showing.add_argument(
        "--parent",
        type=int,
        help="the pid of the process that started it, whose exit ends it (default: its parent now)",
    )
    commands.add_parser(
        "tmux-status",
        help="print the menu bar's title for a tmux status line, coloured by the daemon's verdict; always exits 0, since tmux shows what is printed whatever the exit",
    )
    logging_in = commands.add_parser(
        "login",
        help="set the brain up on a home with none, or log it in again or onto another account, at this terminal; exits 0 only when it holds the login asked for after",
    )
    logging_in.add_argument(
        "--console",
        action="store_const",
        const="console",
        default="claudeai",
        dest="method",
        help="log the brain in with an Anthropic Console key, billed to the API, rather than a Claude plan; on a home's first run, pick it on Claude Code's own login screen",
    )
    commands.add_parser("install-client", help="install Hands Client.app into your Applications folder on this Mac")
    commands.add_parser(
        "install-fritter",
        help="copy the fritter hands' package carries and write, beside it in <home>/bin, the claude that runs every interactive session under it; exits 0 only when that claude is the one on PATH, 3 when it is installed but PATH finds another claude first, 1 when it installed nothing that works",
    )
    commands.add_parser(
        "install-brain",
        help="fetch the Claude Code release the brain is pinned to into the brain's directory, checked against the checksum hands carries for it, unless it is there already; exits 0 only when it is there",
    )
    commands.add_parser(
        "smoke",
        help="take three spoken turns through the hands that is running, as a call from the phone's page, with a session started by the `claude` on PATH, and say of each part of the pipeline whether it did its share: heard, answered, spoken, typed into the session, the session's answer told back aloud; exits 0 only when every part did",
    )
    commands.add_parser(
        "restart",
        help="start the running daemon again, in the same process, on the code, prompt, and brain setup on disk now, and wait until its pipeline is running; exits 0 only when it is (the plugin's /hands:restart runs this)",
    )
    commands.add_parser(
        "update",
        help="bring the code this hands runs from up to date, its fritter, and the brain's Claude Code, then restart the running daemon onto it as `hands restart` does and say the commit it runs: from the uv tool environment, install the current master of github.com/promptctl/cc-hands; from a checkout's own .venv, pull the checkout (fast-forward only) and sync it; exits 0 only when hands runs what it updated again; a step that fails stops it, and hands is not restarted, while install-fritter finding another claude first on the caller's PATH is said and gone past (the brain's hands:update skill runs this)",
    )
    commands.add_parser(
        "devices",
        help="print each audio device config.toml's input_device and output_device can name, those hands can hear on and those it can play on, by the name hands matches, with the system's default marked; exits 0 when it listed them, 1 when PortAudio cannot be loaded",
    )
    commands.add_parser(
        "phone",
        help="show a private QR code and link for the phone’s talk page",
    )
    filing_tickets = commands.add_parser(
        "file-tickets",
        help="file a ticket, at the top of EPIC in the lit backlog of the directory it runs in, for each warning and error in the audit log no open ticket there has, grouped by cause, and comment on the ticket that has one seen again; files nothing twice, however often it runs; exits 0 only when every ticket and comment was filed",
    )
    filing_tickets.add_argument("epic", help="the epic the tickets are filed under")
    log = commands.add_parser(
        "log", help="print the newest audit log lines, then each new one as it is written, until Ctrl-C"
    )
    log.add_argument("-n", "--lines", type=int, default=20, help="how many of the newest lines to print first")
    recalling = commands.add_parser(
        "recall",
        help="print what was said, sent to a session, and answered for one, oldest first, from the audit log: the newest moments that hold every word given, or the newest of all with none",
    )
    recalling.add_argument("words", nargs="*", help="words every moment printed holds, in any case")
    recalling.add_argument(
        "-n", "--most", type=int, default=20, help="how many of the newest matching moments to print"
    )
    arguments = parser.parse_args(argv)
    try:
        # HANDS_HOME is read only when --home is not given, so a bad one never stands in the way of an explicit home.
        # A relative --home is this directory's, made absolute here, since the home is written into the shim.
        named_home = cast(Path | None, vars(arguments)["home"])
        if application is not None:
            if named_home is not None and named_home.absolute() != application.root:
                raise Rejected("The app uses its own data folder. Open Hands to check its location.")
            home = application
        else:
            home = default_home(os.environ) if named_home is None else Home(named_home.absolute())
    except Rejected as error:
        print(f"hands: {error}", file=sys.stderr)
        return 2
    # [LAW:single-enforcer] one terminal and one audit sink for the whole process, from before anything it logs.
    with logging_to(clock, home) as audit_log:
        match arguments.command:
            case "run":
                crossed = handed_over(
                    parser.error,
                    arguments.restarted,
                    arguments.listening_mode,
                    arguments.brain_handover,
                )
                # [LAW:no-ambient-temporal-coupling] the brain's turn is taken at the door, its descriptor closed as it is
                # read: it crossed the exec inheritable, and a child posix_spawned, as the indicator and fritter are,
                # keeps every inheritable descriptor open.
                handover = None if crossed is None else taken(crossed)
                parent: int | None = arguments.app_parent
                if parent is not None and (not home.application or parent <= 1 or parent != os.getppid()):
                    print("Open Hands in Applications to start voice.", file=sys.stderr)
                    return 1
                # [LAW:no-ambient-temporal-coupling] before the run reads its configuration, which may fetch a library
                # voice: the token is in the process's environment by then. The run's alone, as the one command that
                # fetches a voice, so no other starts the keychain's reader; once there is a log, which tells of it.
                from hands.voice.library import hub_token

                if not home.application and sys.platform == "darwin" and (
                    token := hub_token(parties.children_on(clock, audit_log.record), os.environ)
                ) is not None:
                    os.environ["HF_TOKEN"] = token
                # [LAW:one-source-of-truth] the live environment, not a copy of it: a restart is execv in this process, so
                # what the start and every weigh of an edit judge is what the restart runs in.
                return run_daemon(
                    clock,
                    parties,
                    home,
                    pin,
                    os.environ,
                    audit_log,
                    handover,
                    arguments.model,
                    arguments.listening_mode,
                    parent,
                )
            case "host":
                return host_daemon(clock, parties, home, audit_log, restarted=arguments.restarted)
            case "tmux-status":
                return show_segment(clock, parties.processes, home)
            case _:
                return commanded(clock, parties, home, pin, release, audit_log.record, arguments)


def indicator_pid(text: str) -> Pid | Literal["headless"]:
    """[LAW:parse-dont-validate] --restarted's value as the pid of the indicator the run before showed, which this run
    signals: never 0 or negative, a signal to either being one to a whole group of processes."""
    if text == "headless":
        return "headless"
    try:
        return parse_pid(int(text))
    except (ValueError, Rejected) as error:
        raise argparse.ArgumentTypeError(f"{text!r} is not a process id") from error


def descriptor_flag(text: str) -> Descriptor:
    """[LAW:parse-dont-validate] --brain-handover's value as the descriptor of the shared memory the run before wrote the
    brain's turn to."""
    try:
        return parsed(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def listening_mode_flag(text: str) -> ListeningMode:
    """[LAW:parse-dont-validate] --listening-mode's value as the listening mode it names."""
    try:
        return parse_listening_mode(text)
    except Rejected as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def older_level_flag(text: str) -> ListeningMode:
    """[LAW:parse-dont-validate] --level's value, as a hands from before the listening mode had its name passes it, as
    the listening mode it names: its "engaged" is conversation."""
    return listening_mode_flag("conversation" if text == "engaged" else text)


def model_flag(text: str) -> OfferedModel:
    """[LAW:parse-dont-validate] --model's value as the model hands runs on that it names; raises Rejected naming the
    flag, never the file. [LAW:nothing-unseen] parsed at the door, not by argparse, so a model refused is the start's own
    refusal and on its event: a restart carries the run's --model across an update to a release that may not offer it."""
    try:
        return parse_model(text)
    except Rejected as error:
        raise Rejected(f"--model: {error}") from error


def host_daemon(clock: Clock, parties: Parties, home: Home, audit_log: audit.AuditLog, *, restarted: bool) -> int:
    """`hands host`: a host's agent, on a home it holds; started again in this process when it is told to restart.

    [LAW:nothing-unseen] like `hands run`, a command not inside a hands.command event, which held open over the agent
    would make every unit of work it runs a part of its trace: its one event, `hands.host`, is emitted as it ends."""
    match hold(clock, home, audit_log.record, restarted=restarted):
        case Running(pid=pid):
            # The heartbeat, the socket, and the sessions are the running hands'.
            print(f"hands host: {holding(home, pid)} is already running on {home.root}, as pid {pid}", file=sys.stderr)
            return 1
        case None:
            pass
    # Imported here so that no other command loads aiohttp's client and cryptography.
    from hands.daemon.hostrun import Unstarted, host_here
    from hands.sessions.typing import FritterSockets

    began = wide.begun(clock)
    # No watchdog: an agent whose loop stops turning is read as not responding, from its heartbeat.
    heart = heartbeat.Heart(home.status, os.getpid(), clock.wall(), heartbeat.HEARTBEAT, lambda: None, clock)
    try:
        terminals = parties.terminals_on(parties.children_on(clock, audit_log.record), os.environ)
        ended = host_here(
            clock, parties.processes, home, heart, audit_log.record, terminals, FritterSockets(guard=clock if home.application else None), os.environ
        )
    except BaseException as error:
        wide.ended("hands.host", audit_log.record, began, error, pid=os.getpid())
        raise
    match ended:
        case Unstarted(why=why):
            # [LAW:nothing-unseen] why it would not start is said where it was run and in its event, alike.
            print(f"hands host: {why}", file=sys.stderr)
            wide.ended(
                "hands.host",
                audit_log.record,
                began,
                None,
                wide.exited(1, f"it could not start: {why}"),
                pid=os.getpid(),
                exit_code=1,
                ended="refused",
                restarted=restarted,
            )
            return 1
        case "restart" | "quit":
            wide.ended(
                "hands.host",
                audit_log.record,
                began,
                None,
                None,
                pid=os.getpid(),
                exit_code=0,
                ended=ended,
                restarted=restarted,
            )
    if ended == "restart":
        # [LAW:one-source-of-truth] the agent after a restart is this one again, on the code on disk now.
        execv(invocation(home, "host", "--restarted"))
    return 0


def reserve_desk(home: Home) -> None:
    """The service owns the talk key for its process lifetime just like the audio and home locks."""
    from hands.voice import talkkey
    from hands.voice.phoneaddress import PHONE_HOST

    root = home.root
    key = talkkey.claim(root, inherited(talkkey.key_file(root)))
    if key is None:
        raise CannotStart("The talk key for this installation is already in use.", remedy=Remedy.KEY)
    try:
        os.set_inheritable(key, True)
        check_port(PHONE_HOST, home.phone_port)
    except BaseException:
        os.close(key)
        raise


def check_port(host: str, port: int) -> None:
    """Check availability before starting the brain. Only the real listener proves readiness."""
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((host, port))
        except OSError as error:
            raise CannotStart(f"Can't listen on phone port {port}.", remedy=Remedy.PORT) from error


def run_daemon(
    clock: Clock,
    parties: Parties,
    home: Home,
    pin: pinned.Pin,
    environment: Mapping[str, str],
    audit_log: audit.AuditLog,
    handover: Handover[HandedIn] | None,
    model: str | None,
    mode_flag: ListeningMode | None,
    parent: int | None = None,
) -> int:
    """`hands run`: the daemon, whose units of work are its start and every one it runs, never one command's.

    [LAW:nothing-unseen] it is a command not inside a hands.command event: held open over the run, that event would
    make every unit of work the daemon runs a part of its trace, and a restart, exec'd in its place, never ends it.
    """
    match hold(clock, home, audit_log.record, restarted=handover is not None):
        case Running(pid=pid):
            # Told where it was run, and nothing of the home touched: the heartbeat, the sockets, and the indicator
            # are the running daemon's. A run that never held the home was never a start, so it writes no hands.start.
            print(f"hands: {holding(home, pid)} is already running on {home.root}, as pid {pid}", file=sys.stderr)
            return 1 if parent is None else Remedy.BUSY
        case None:
            pass
    run_start = Start(handover is not None, clock)
    # [LAW:nothing-unseen] the --model that outranks the file's, and the --listening-mode, None where there was none, the
    # listening mode chosen for the desk to start in, and what the run before handed of the brain's turn, said by a start
    # refused first.
    run_start.heard(
        model_flag=model,
        listening_mode_flag=mode_flag,
        listening_mode_chosen=starts_at(handover),
        **start_facts(brain_of(handover)),
    )
    # Refused at the door, a run holds no heartbeat yet, and leaves the one there to what wrote it: a running hands,
    # or a crash the next run must read. A restart's run holds it already, since it holds the home: the run before it
    # beat starting under this pid, which it keeps. Before the settings are read there is no collector: the start ends
    # on the log alone. [LAW:nothing-unseen] so does a start anything else ends before the run's launch could end it.
    held: heartbeat.Heart | None = None
    with (
        run_start.ending(audit_log.record),
        watchdog.watching(home.hang, parties.watchdog_timer) as kick_watchdog,
    ):
        heart = heartbeat.Heart(home.status, os.getpid(), clock.wall(), heartbeat.HEARTBEAT, kick_watchdog, clock)
        try:
            held = None if handover is None else heart
            # Read once the home is this run's, before its first heartbeat replaces it. A restart's run before it was
            # told to stop, which is no crash, however long the start took that its last heartbeat may read as gone quiet.
            after_crash = handover is None and crashed_before(clock, parties.processes, home)
            run_start.heard(after_crash=after_crash)
            settings = door(home, pin, parties.machine, environment, model, run_start)
            if sys.platform == "darwin":
                from hands.voice import talkkey

                if hold(clock, DeskAudio(home.root if home.application else talkkey.directory()), audit_log.record, restarted=handover is not None):
                    raise CannotStart(
                        "Another Hands installation is using audio. Quit it or finish its voice check first.",
                        remedy=Remedy.AUDIO,
                    )
                if home.application:
                    reserve_desk(home)
        except CannotStart as cannot:
            run_start.ended(audit_log.record, cannot)
            refuse(cannot, held)
            return 1 if parent is None else cannot.remedy
        try:
            ran: Literal["quit"] | Handover[Handing] | CannotStart = run_here(
                clock, parties, home, pin, environment, handover, after_crash, settings, heart, audit_log, run_start, parent
            )
        except* Unheard as unavailable:
            if parent is None:
                raise
            ran = CannotStart(f"Couldn’t load the wake word. {unavailable}", remedy=Remedy.WAKE)
            refuse(ran, heart)
        except* PortBusy:
            if parent is None:
                raise
            ran = CannotStart("Another app is using a Hands network port.", remedy=Remedy.PORT)
            refuse(ran, heart)
        except* CannotStart as cannot:
            # The run's launch ended the start, failed with this reason, on the edge the settings chose. A start is
            # refused once, and said so even where another error raised with it is raised on past this block.
            match cannot.exceptions:
                case (CannotStart() as reason,):
                    refuse(reason, heart)
                    ran = reason
                case _:
                    raise
        match ran:
            case CannotStart() as refused_start:
                return 1 if parent is None else refused_start.remedy
            case "quit":
                return 0
            case Handover() as next_run:
                # The brain's turn is written to shared memory as the step before the exec: its login is held in it only
                # from here to the run after's door.
                crossing = written(next_run, clock, audit_log.record)
                # [LAW:one-source-of-truth] the run after a restart is this one again, on what this one hands over and
                # the --model its settings hold.
                execv(
                    invocation(
                        home,
                        "run",
                        *arguments(crossing),
                        *(() if parent is None else (f"--app-parent={parent}",)),
                        *(() if settings.model is None else (f"--model={settings.model}",)),
                    ),
                    *kept(crossing),
                )


def commanded(
    clock: Clock,
    parties: Parties,
    home: Home,
    pin: pinned.Pin,
    release: pinned.Source,
    record: audit.Record,
    arguments: argparse.Namespace,
) -> int:
    """Run the command `arguments` name as one unit of work, and its exit code.

    [LAW:nothing-unseen] the one layer every command but `run` and `tmux-status` passes through, so each invocation is one hands.command
    event: the command, its arguments as parsed, its exit code, and how long it took. It ends failed where the command
    exits nonzero, with the code and the reason the command gave, and the unit of work a command runs inside it is in its trace. Written
    to the audit log alone, as every process but the daemon's run writes its events: a command never waits on a
    collector, or on a config.toml the daemon has yet to accept.
    """
    with wide.unit("hands.command", record, wide.begun(clock)):
        # The home the command ran on, wherever it came from: --home, HANDS_HOME, or ~/.hands.
        wide.annotate(command=arguments.command, home=home.root, **as_facts(arguments))
        ended = dispatch(clock, parties, home, pin, release, arguments, record)
        wide.annotate(exit_code=exits.code_of(ended))
        match ended:
            case exits.Failed(code=code, why=why):
                wide.fail(wide.exited(code, why))
            case 0:
                pass
    return exits.code_of(ended)


def as_facts(arguments: argparse.Namespace) -> dict[str, wide.Fact]:
    """A command's arguments as argparse parsed them, each under arguments.<its name>, the words it gathers a tuple."""
    return {f"arguments.{name}": as_fact(value) for name, value in vars(arguments).items() if name != "command"}


def as_fact(value: object) -> wide.Fact:
    """One parsed argument as a fact: argparse admits no other kind than these, so one is a parser added here without it."""
    match value:
        case None | bool() | int() | str() | Path():
            return value
        case list():
            # recall's words, nargs="*".
            return tuple(map(as_fact, cast(list[object], value)))
        case other:
            # [LAW:no-silent-failure] raised in the command's event, rather than the event lost as its line is written.
            raise TypeError(f"an argument parsed as a {type(other).__name__}, which no hands.command event carries")


def dispatch(
    clock: Clock,
    parties: Parties,
    home: Home,
    pin: pinned.Pin,
    release: pinned.Source,
    arguments: argparse.Namespace,
    record: audit.Record,
) -> exits.Exit:
    """Run the command `arguments` name, other than `run`, recording through `record`; its exit code."""
    # What runs the command's children: on its clock, each child's event recorded with its own.
    children = parties.children_on(clock, record)
    processes, machine = parties.processes, parties.machine
    match arguments.command:
        case "status":
            return report(clock, processes, home)
        # Each imported here, so that no other command loads cryptography, which a join code's certificate is read with.
        case "enroll":
            from hands.daemon import joining
            from hands.sessions.enrollment import own_host

            hostname = socket.gethostname()
            return joining.enroll_host(clock, home, arguments.name, arguments.hub, own_host(hostname), hostname)
        case "unenroll":
            from hands.daemon import joining

            return joining.unenroll_host(home, arguments.name)
        case "join":
            from hands.daemon import joining

            return joining.join_hub(
                home, joining.pasted_code, processes, clock.wall, lambda: clock.sleep_blocking(LOOK_SECONDS)
            )
        case "check":
            granted = None
            if sys.platform == "darwin" and not home.application:
                from hands.voice import eventtap

                granted = eventtap.granted()
            return check(
                children, processes, parties.terminals_on, home, pin, machine, granted, arguments.verbose,
                parties.inspect_prompt,
            )
        case "log":
            return tail_log(clock, home, arguments.lines)
        case "file-tickets":
            return file_tickets(children, home, Path.cwd(), arguments.epic, record)
        case "recall":
            return recall_moments(clock, home, record, arguments.words, arguments.most)
        case "phone":
            return show_phone(children, home)
        case "devices":
            if sys.platform == "linux":
                print("This hub uses the microphone and speaker on the connected client.")
                return 0
            return list_devices(open_portaudio)
        case "login":
            return login(children, home, pin, machine, arguments.method, record)
        case "install-client":
            if sys.platform != "darwin":
                return refused("hands install-client", 1, "Hands Client.app runs on macOS")
            from hands.client.bundle import install

            try:
                application = install(children, Path.home() / "Applications")
            except (OSError, RuntimeError) as error:
                return refused("hands install-client", 1, str(error))
            print(f"Open {application} to connect to your Hands hub.")
            return 0
        case "install-fritter":
            return install_fritter(clock, home, record)
        case "install-brain":
            return install_brain(clock, home, pin, release, record)
        case "restart":
            return asked_to_restart(clock, processes, home)
        case "update":
            return updated(children, processes, home)
        case "smoke":
            if sys.platform == "linux":
                return refused("hands", 1, "the desk smoke test needs macOS speech. Use `hands phone` to call this hub")
            # Imported here so that no other command loads aiortc.
            from hands.daemon.smoke import run_smoke

            return run_smoke(children, parties.pseudoterminals_on(clock, record), processes, home)
        case "indicator":
            if sys.platform == "linux":
                return refused("hands", 1, "the menu-bar indicator needs a Mac. Use `hands status` on this hub")
            # Imported here so that nothing else in `hands` loads AppKit.
            # [LAW:no-ambient-temporal-coupling] the parent is read before AppKit loads, not after: a parent that exits
            # in that second would leave this process watching its new one, pid 1, forever.
            parent = os.getppid() if arguments.parent is None else arguments.parent
            from hands.daemon.menubar import show

            return show(children, processes, home, parent)
        case other:
            raise AssertionError(f"argparse admitted an unknown command {other!r}")


def door(
    home: Home,
    pin: pinned.Pin,
    machine: configdir.Machine,
    environment: Mapping[str, str],
    model: str | None,
    run_start: Start,
) -> Settings:
    """What a run that holds its home checks before its first heartbeat, each in a moment: the event tap's grant and the
    settings it starts on. CannotStart where either is missing. What the home's files and the environment refuse is the start's
    preflight's to say, a step of its own once the run has its heartbeat (hands.daemon.preflight), and said here beside settings
    that do not parse, since a run whose settings choose where it is recorded never reaches that step: what that
    preflight found reaches `run_start`'s event as the step's would."""
    if sys.platform == "darwin":
        from hands.voice import eventtap, talkkey

        if home.application:
            from hands.daemon.audiosetup import Authorization, Permissions

            access = Permissions.installed()
            if access.microphone() != Authorization.AUTHORIZED or not access.keyboard():
                raise CannotStart("Open Hands to check Microphone and Input Monitoring.", remedy=Remedy.ACCESS)
        elif not eventtap.granted():
            with talkkey.ownership(talkkey.directory()) as desk_owns_key:
                if desk_owns_key:
                    eventtap.ask()
                    raise CannotStart(f"{readiness.grant(False).said}, then run hands again.")
    # [LAW:single-enforcer] the one read of the settings a run starts on: the export edge, the run, and the watch for
    # an edit to them all take these.
    try:
        return load(home, None if model is None else model_flag(model))
    except Rejected as error:
        checked = preflight.preflight(home, pin, machine, environment)
        run_start.heard(**checked.facts())
        raise CannotStart(preflight.start_refusal(preflight.beside(checked, error))) from error


@dataclass(frozen=True)
class Running:
    """A home a daemon already runs on, as its lock answered a run that asked for it: the daemon's pid."""

    pid: int


def hold(clock: Clock, home: Home | DeskAudio, record: Callable[[wide.WideEvent], None], *, restarted: bool) -> Running | None:
    """Lock the home or desk audio for the rest of this process. A competing owner is identified by pid.

    [LAW:single-enforcer] the one test of whether a daemon runs on the home, made before anything of the home is
    written: a run that finds it held leaves the heartbeat, the socket, and the indicator to the daemon running.
    A POSIX record lock is the process's, kept across a restart's exec through the inheritable descriptor, so the same
    pid takes it again; the kernel lets it go when the process ends, however it ends, so a crash leaves no stale lock.

    [LAW:nothing-unseen] the ask is a unit of work of its own, `hands.hold`, on the log alone, since there is no collector
    before the settings are read. A home a daemon holds is the lock's answer, not a failure, since hands is running;
    except to a restart's run, the process that held the home: it lost the lock, and hands ends with it.
    """
    acquired = _acquire(clock, home, record, restarted=restarted)
    return acquired if isinstance(acquired, Running) else None


@contextmanager
def during_setup(clock: Clock, home: Home | DeskAudio, record: Callable[[wide.WideEvent], None]) -> Generator[Running | None]:
    """The same exclusion as a run, held for just one setup action by the serialized guide."""
    if inherited(home.lock) is not None:
        # POSIX closes release *all* of this process's locks on the same file.
        yield Running(os.getpid())
        return
    acquired = _acquire(clock, home, record, restarted=False)
    if isinstance(acquired, Running):
        yield acquired
        return
    try:
        os.set_inheritable(acquired, False)
        yield None
    finally:
        os.close(acquired)


class SetupAccess:
    """[LAW:single-enforcer] A POSIX lock belongs to the process. Only the last user can close it."""

    def __init__(self, clock: Clock, home: Home, record: Callable[[wide.WideEvent], None]) -> None:
        self.clock = clock
        self.home = home
        self.record = record
        self._mutex = threading.Lock()
        self._lease = ExitStack()
        self._users = 0

    @contextmanager
    def hold(self) -> Generator[Running | None]:
        owner = None
        with self._mutex:
            if not self._users:
                owner = self._lease.enter_context(during_setup(self.clock, self.home, self.record))
                if owner:
                    self._lease.close()
            if not owner:
                self._users += 1
        try:
            yield owner
        finally:
            if not owner:
                with self._mutex:
                    self._users -= 1
                    if not self._users:
                        self._lease.close()

    def holder(self) -> int | None:
        with self._mutex:
            if self._users:
                return os.getpid()
            return lock_owner(self.home.lock)


def lock_owner(path: Path) -> int | None:
    try:
        with path.open("rb") as lock:
            return holder(lock.fileno())
    except FileNotFoundError:
        return None


def _acquire(
    clock: Clock, target: Home | DeskAudio, record: Callable[[wide.WideEvent], None], *, restarted: bool
) -> Running | int:
    path = target.lock
    event, resource = ("hands.hold", "home") if isinstance(target, Home) else ("hands.audio", "desk audio")
    with wide.unit(event, record, wide.begun(clock), ("retries",)):
        wide.annotate(pid=os.getpid(), restarted=restarted)
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Never closed: closing any descriptor of the file would let the process's lock go. A restart's run locks again
        # through the one the run before it opened, so restarts open no more of them.
        descriptor = inherited(path)
        if descriptor is None:
            descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
            os.set_inheritable(descriptor, True)
        while True:
            try:
                fcntl.lockf(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                wide.annotate(holder=None)
                return descriptor
            except BlockingIOError:
                # [LAW:one-source-of-truth] the lock names who holds it; the heartbeat may still be an earlier run's.
                # None where the holder let go between the two asks, so the home is free to take, and is asked again.
                pid = holder(descriptor)
                if pid is not None:
                    os.close(descriptor)
                    wide.annotate(holder=Running(pid))
                    if restarted:
                        wide.fail(f"a restart's run lost its {resource} to pid {pid}")
                    return Running(pid)
                wide.count(retries=1)


def holding(home: Home, pid: int) -> str:
    """The hands that holds the home as `pid`, as its heartbeat names it: hands, where the heartbeat is not yet its own."""
    try:
        status = heartbeat.read(home.status)
    except (Rejected, OSError):
        # What the heartbeat cannot say is the holder's to say: here, only which hands holds the home goes unnamed.
        return "hands"
    return heartbeat.who(status.writer) if status is not None and status.pid == pid else "hands"


def inherited(path: Path) -> int | None:
    """The descriptor on `path` this process already has open: a restart's run has the one the run before it opened."""
    try:
        target = path.stat()
    except FileNotFoundError:
        return None
    for name in os.listdir("/dev/fd"):
        try:
            found = os.fstat(int(name))
        except OSError:
            # The descriptor listdir read /dev/fd through, closed before it is asked about.
            continue
        if (found.st_dev, found.st_ino) == (target.st_dev, target.st_ino):
            return int(name)
    return None


def holder(descriptor: int) -> int | None:
    """The pid of the process whose lock on `descriptor`'s file refused this one's, or None where none holds it now."""
    if sys.platform == "linux":
        # Linux LP64 flock stores type and whence first; the trailing pad completes its native alignment.
        shape = "hhqqi0q"
        query = struct.pack(shape, fcntl.F_WRLCK, os.SEEK_SET, 0, 0, 0)
        type_field, pid_field = 0, 4
    else:
        shape = "qqihh"
        query = struct.pack(shape, 0, 0, 0, fcntl.F_WRLCK, os.SEEK_SET)
        type_field, pid_field = 3, 2
    reply = cast(tuple[int, ...], struct.unpack(shape, fcntl.fcntl(descriptor, fcntl.F_GETLK, query)))
    kind, pid = reply[type_field], reply[pid_field]
    return None if kind == fcntl.F_UNLCK else pid


def recording_health(log: audit.AuditLog, exports: Exports) -> tuple[heartbeat.Degradation, ...]:
    """The menu service has no terminal. Its heartbeat carries the same recovery advice."""
    issues = list(exports.degraded())
    if log.incomplete:
        issues.append(heartbeat.HISTORY_GAP)
    if log.cleanup_pending:
        issues.append(heartbeat.HISTORY_CLEANUP)
    return tuple(issues)


def run_here(
    clock: Clock,
    parties: Parties,
    home: Home,
    pin: pinned.Pin,
    environment: Mapping[str, str],
    handover: Handover[HandedIn] | None,
    after_crash: bool,
    settings: Settings,
    heart: heartbeat.Heart,
    audit_log: audit.AuditLog,
    run_start: Start,
    parent: int | None = None,
) -> Literal["quit"] | Handover[Handing]:
    """hands run in this process, on what the run before handed over if it was one, until it is told to stop: a quit, or
    a restart and what it hands the next run.
    Raises CannotStart where it cannot start, once its heartbeat says starting."""
    # [LAW:no-ambient-temporal-coupling] the first heartbeat goes out before Pipecat is imported and its models load,
    # seconds of silence in which the file would otherwise still name the process that died.
    heart.beat("starting", None, 0, listening=False, degraded=())
    run_start.heard(
        previous_indicator=None if handover is None or handover.indicator is None else parties.indicators.retire(handover.indicator, clock)
    )
    # [LAW:dataflow-not-control-flow] every run shows itself through an indicator it started, on the code it runs: one
    # kept across a restart would judge this run's heartbeat by the code the run before had.
    shown = parties.indicators.show(home) if sys.platform == "darwin" and parent is None else None
    # [LAW:nothing-unseen] the pid a restart hands on to be retired, so the start says which indicator it showed.
    run_start.heard(indicator=shown)
    # [LAW:one-source-of-truth] what the collector is failing to take is folded from the Exported lines as they are written.
    exports = Exports(audit_log.record, clock)
    degraded = partial(recording_health, audit_log, exports)
    # [LAW:one-source-of-truth] the one owner of the desk's listening mode, made before the run and read after it, so a
    # restart carries the mode last chosen, or, where the run never stepped its desk, the one it was to start at: the run
    # is handed it as the tools' and pages' Listening and the driver's Driving, and the run's end as Listened.
    modes = ListeningModes(starts_at(handover))
    # [LAW:one-source-of-truth] the brain's newest main turn, made before the run from what the run before handed and read
    # after it, as the modes are: the run's Newest holds the turn handed from its first moment, and what it hands on.
    carried = Carried(brain_of(handover))
    with exporting(settings.config.collector, exports.record, clock) as exported:
        record = told_on_terminal(exported)
        ending = asyncio.run(
            launch(
                lambda: loaded(
                    clock,
                    parties,
                    home,
                    pin,
                    environment,
                    settings,
                    heart,
                    record,
                    degraded,
                    after_crash,
                    run_start,
                    modes,
                    modes,
                    carried,
                ),
                modes,
                heart,
                degraded,
                lambda: edited(home, pin, parties.machine, environment, record, settings, clock),
                record,
                run_start,
                clock,
                parent=parent,
                probes=parties.probes,
            )
        )
    match ending:
        case "quit":
            return "quit"
        case "restart":
            return Handover(shown, modes.last_chosen, carried.handing())


# hands' run, given the Stop that every cause of its end is told to; it ends saying what it knew last.
type Run = Callable[[Stop], Coroutine[object, object, Ended]]


async def launch(
    load: Callable[[], Run],
    modes: Listened,
    heart: heartbeat.Heart,
    degraded: Callable[[], tuple[heartbeat.Degradation, ...]],
    edited: Callable[[], Coroutine[object, object, audit.SettingsEdited]],
    record: audit.Record,
    run_start: Start,
    clock: Clock,
    *,
    parent: int | None = None,
    probes: Probes | None = None,
) -> Ending:
    """The run `load` makes, with that load, which imports Pipecat, as the first step of its start; then how it was told
    to end, or, where it failed, every failing cause's error raised together as one group. `modes` is the listening mode
    the run's desk is in and the one last chosen, which its event says.
    A run that ends before it was ready ends its start here: failed with what it raised, or cancelled, told to stop first.

    [LAW:single-enforcer] a SIGTERM, a terminal's Ctrl-C, the terminal closing (SIGHUP), the restart signal, the q key,
    a failed background task, the pipeline ending on its own, an edit to the settings (`edited` returning one that
    parses), a watch on them that fails, and whatever raised out of the run are all told to one Stop, whose handlers
    are in before the import, so a stop is heard in every phase. [LAW:nothing-unseen] the run is one `hands.run` event,
    emitted here as it ends: every cause told, in order, and the end read off them, which is what this returns or raises.
    The last heartbeat is written here, by the one place that knows whether a restart follows it.
    """
    began = wide.begun(clock)
    stop = Stop()

    def heard(watch: asyncio.Task[audit.SettingsEdited]) -> None:
        if watch.cancelled():
            return
        if (error := watch.exception()) is not None:
            stop.tell(Failing("settings unreadable", error))
            return
        # A run already ending says nothing of an edit it does not restart on; the next start reads the file as edited.
        if stop.told:
            return
        # The settings take effect as everything else on disk does: in a run started again on them.
        record(watch.result())
        stop.tell(SettingsEdited())

    async def follow_controller(pid: int) -> None:
        # [LAW:no-ambient-temporal-coupling] An orphan cannot be adopted by another Finder launch.
        while os.getppid() == pid:
            await clock.sleep(0.25)
        stop.tell(ParentGone())

    controller: asyncio.Task[None] | None = None
    if parent is not None:
        monitor: Coroutine[object, object, None] = follow_controller(parent)
        controller = asyncio.create_task(monitor)
    loop = asyncio.get_running_loop()
    for signal_number in STOP_SIGNALS:
        loop.add_signal_handler(signal_number, stop.tell, Signalled(signal_number))
    try:
        with run_start.ending(record):
            watching = asyncio.create_task(edited())
            watching.add_done_callback(heard)
            try:
                try:
                    # No session has joined before the hooks are served, which is after the import.
                    run = await start(
                        lambda: off_loop(load, "the Pipecat import"), heart, lambda: 0, degraded, stop, clock
                    )
                    last = Ended(None, 0) if run is None else await run(stop)
                finally:
                    # [LAW:no-ambient-temporal-coupling] the watch ends, and what it heard is told, before the end is read
                    # off the stop, however the run went.
                    await cancel_and_wait(watching)
                    if probes is not None:
                        await off_loop(probes.close, "stopping startup checks")
                    if controller is not None:
                        await cancel_and_wait(controller)
                        # [LAW:no-ambient-temporal-coupling] Once all helpers are gone, a
                        # late Quit must end the process even during the final beat or exec.
                        _ = loop.remove_signal_handler(signal.SIGTERM)
                match stop.end:
                    case Failed():
                        # A run that failed leaves its last heartbeat naming a pid that is gone, or, as it restarts, one
                        # that stops beating, and neither reads as stopped.
                        pass
                    case ending:
                        # Restart requests are heard until this beat. A supervised Quit is definitive even after it.
                        heart.beat(
                            LAST_BEAT[ending], last.last_audio_out, last.live_sessions, listening=False, degraded=()
                        )
            except BaseException as error:
                stop.tell(Failing("escaped", error))
            # [LAW:nothing-unseen] the listening mode the desk was in, the one last chosen, which a restart starts in, and
            # the choices asked for that it never took, however the run ended.
            listened: dict[str, wide.Fact] = {
                "listening_mode": modes.mode,
                "listening_mode_chosen": modes.last_chosen,
                "choices_untaken": modes.unanswered,
            }
            match stop.end:
                case Failed() as failed:
                    raised = failed.raised()
                    wide.ended(
                        "hands.run",
                        record,
                        began,
                        raised,
                        stopped_by=stop.named,
                        ending="failed",
                        pid=os.getpid(),
                        **listened,
                    )
                    # Raised inside the start's end, so a start the run never readied ends failed with it.
                    raise raised
                case ending:
                    wide.ended(
                        "hands.run",
                        record,
                        began,
                        None,
                        stopped_by=stop.named,
                        ending=ending,
                        pid=os.getpid(),
                        **listened,
                    )
                    return ending
    finally:
        # From here a signal has its default effect again: nothing is left to stop gracefully.
        for signal_number in STOP_SIGNALS:
            loop.remove_signal_handler(signal_number)


def loaded(
    clock: Clock,
    parties: Parties,
    home: Home,
    pin: pinned.Pin,
    environment: Mapping[str, str],
    settings: Settings,
    heart: heartbeat.Heart,
    record: audit.Record,
    degraded: Callable[[], tuple[heartbeat.Degradation, ...]],
    after_crash: bool,
    run_start: Start,
    listening: Listening,
    driving: Driving,
    carried: Carried,
) -> Run:
    """hands' run, once the seconds it takes to import Pipecat have passed."""
    if home.application:
        # The home is locked and the heartbeat is running while we check the local models.
        from hands.daemon.speech import for_voice

        for_voice(home, clock, record)
    # Imported here, so that `hands status` answers without loading Pipecat.
    from hands.daemon.run import Configured, configured_from, run
    from hands.sessions.typing import FritterSockets

    path = environment.get("PATH", "")
    processes, machine = parties.processes, parties.machine
    # [LAW:one-source-of-truth] the run's one children, on its clock, each child's event recorded with the run's: what
    # its terminals, its screen and its configure are built on here, and the run itself runs on. The brain's start makes
    # its own on the same clock and record, as `mind` hands it them.
    children = parties.children_on(clock, record)
    # [LAW:effects-at-boundaries] the run's adapter of the user's tmux servers, on its children, through the tmux the run's
    # environment runs, found once; the brain's start makes its own with `terminals_on`, on the children it makes. Its
    # fritters' and the Mac's screen's are built with the run.
    terminals = parties.terminals_on(children, environment)
    if sys.platform == "darwin":
        from hands.sessions.launchservices import LaunchServices
        from hands.sessions.nsapplescript import NSAppleScripts
        from hands.voice import memory, mlxthread

        mlxthread.call(memory.limit_cache)
        screen = LaunchServices(children, NSAppleScripts(clock, record))
    else:
        screen = None
    start_brain = brain_start(parties)
    # This run is hands running, and the backend it reaches is the one it was configured on.
    running = readiness.Ready("hands running", f"hands is running here: pid {os.getpid()}")

    def surveyed(read: Configured | CannotStart) -> None:
        match read:
            case Configured(voice=voice):
                reached: readiness.Finding = readiness.reaching(voice.llm)
            case CannotStart() as error:
                # Refused on its home's files, its login, a Claude Code it could not ask, or its kept voice's fetch: the reason
                # names each, so the line claims none.
                reached = readiness.unstartable(str(error))
        survey(
            readiness.check(
                children, processes, home, path, True if screen is not None else None, reached, running, partial(keyboards, terminals, processes)
            )
        )

    return lambda stop: run(
        partial(configured_from, children, home, settings),
        surveyed,
        processes,
        children,
        terminals,
        FritterSockets(guard=clock if home.application else None),
        screen,
        start_brain,
        home,
        heart,
        record,
        degraded,
        stop,
        after_crash,
        environment,
        pin,
        machine,
        run_start,
        OwnModel(home, pin, machine, environment, settings),
        listening,
        driving,
        carried.newest,
    )


def report(clock: Clock, processes: Processes, home: Home) -> exits.Exit:
    now = clock.wall()
    verdict = heartbeat.look(processes, home.status, now)
    # [LAW:nothing-unseen] what the exit code was decided by.
    wide.annotate(verdict=verdict)
    described = heartbeat.describe(verdict, now)
    ended: exits.Exit
    match verdict:
        case heartbeat.Up():
            out, ended = sys.stdout, 0
        case (
            heartbeat.NeverRan()
            | heartbeat.Unresponsive()
            | heartbeat.Down()
            | heartbeat.Stopped()
            | heartbeat.Refused()
        ):
            out, ended = sys.stdout, exits.Failed(1, described)
        case heartbeat.Unreadable():
            out, ended = sys.stderr, exits.Failed(2, described)
    print(described, file=out)
    return ended


def show_segment(clock: Clock, processes: Processes, home: Home) -> int:
    """`hands tmux-status`: one look at the heartbeat, drawn as a tmux status-line segment.

    [LAW:nothing-unseen] it is a command not inside a hands.command event, as the menu bar's looks are not: tmux runs
    one per client every status-interval, so an event for each would repeat the heartbeat into the audit log at that
    rate and push the daemon's own history out of its two segments.
    """
    print(indicator.segment(heartbeat.look(processes, home.status, clock.wall())))
    # A status line shows the segment whatever the exit, so the segment carries the verdict and the exit nothing.
    return 0


def check(
    children: Children,
    processes: Processes,
    terminals_on: TerminalsOn,
    home: Home,
    pin: pinned.Pin,
    machine: configdir.Machine,
    granted: bool | None,
    verbose: bool,
    inspect_prompt: InspectPrompt,
) -> exits.Exit:
    now = children.clock.wall()
    # [LAW:one-source-of-truth] one look at the heartbeat, for whether hands runs and what its brain said of its login.
    running = heartbeat.look(processes, home.status, now)
    if home.application:
        findings = readiness.app_check(children, processes, home, machine, running, inspect_prompt)
    else:
        reached = readiness.configured(children, home, pin, machine, os.environ, running)
        path = os.environ.get("PATH", "")
        findings = readiness.check(
            children,
            processes,
            home,
            path,
            granted,
            reached,
            readiness.daemon(running, now),
            partial(keyboards, terminals_on(children, os.environ), processes),
        )
    wide.annotate(findings=tuple(findings))
    print(checklist(findings, verbose))
    missing = [finding for finding in findings if isinstance(finding, readiness.Missing)]
    unknown = [finding for finding in findings if isinstance(finding, readiness.Unknown)]
    # A piece known to be missing outranks one that could not be looked at: hands is not set up, whatever that one is.
    # [LAW:one-source-of-truth] the findings that decide the exit are the ones its reason names.
    match missing, unknown:
        case [], []:
            return 0
        case [], _:
            return exits.Failed(2, undone(unknown))
        case _:
            return exits.Failed(1, undone(missing))


def undone(findings: Sequence[readiness.Finding]) -> str:
    """The steps that decided a check's exit, each with the first line of what hands says of it: a missing one's, its fix."""
    return "; ".join(f"{finding.step}: {finding.said.partition('\n')[0]}" for finding in findings)


def keyboards(terminals: Terminals, processes: Processes, pids: Sequence[int]) -> list[Keyboard]:
    """The tmux pane whose keys reach each of `pids`, read on a loop of its own: the readiness check runs on none."""
    return asyncio.run(panes.keyboards(terminals, processes, pids, os.environ))


def survey(findings: Sequence[readiness.Finding]) -> None:
    """Say each finding as a run starts: [LAW:nothing-unseen] an up daemon says nothing of what it cannot reach."""
    for finding in findings:
        logger.log(display(finding)[1], finding.said)


def checklist(findings: Sequence[readiness.Finding], verbose: bool) -> str:
    """`hands check`'s lines: each step marked and named, a missing one with what fixes it, aligned on the arrows; with
    `verbose`, each said in full beneath its line, and without it, where that is said when a step is not done."""
    width = max(len(finding.step) for finding in findings)
    lines = [f"{display(finding)[0]} {finding.step:<{width}}{remedy(finding)}".rstrip() for finding in findings]
    full = [[f"    {line}" for line in finding.detail.splitlines()] if verbose else [] for finding in findings]
    undone = not verbose and any(not isinstance(finding, readiness.Ready) for finding in findings)
    return "\n".join(
        [
            *(line for head, body in zip(lines, full, strict=True) for line in (head, *body)),
            *([VERBOSE_HINT] if undone else []),
        ]
    )


VERBOSE_HINT = "`hands check -v` says each step in full"


def remedy(finding: readiness.Finding) -> str:
    """What follows a step's name on its line: the fix of a missing one."""
    return f"  → {finding.fix}" if isinstance(finding, readiness.Missing) else ""


def display(finding: readiness.Finding) -> tuple[str, str]:
    """How `hands check` marks a finding, and the level `hands run` says it at."""
    match finding:
        case readiness.Ready():
            return "✓", "INFO"
        case readiness.Missing():
            return "✗", "WARNING"
        case readiness.Unknown():
            return "?", "WARNING"


def asked_to_restart(clock: Clock, processes: Processes, home: Home) -> exits.Exit:
    """`hands restart`: ask the running daemon to start again, and say how that went."""
    # The brain runs it, and the restart ends the brain: detached, the command outlives that to say how it went.
    answer = detach(clock)
    outcome = restarted(clock, processes, home)
    line = said(outcome, clock.wall())
    out, ended = answered(outcome, line)
    return told(line, out, ended, answer)


def answered(outcome: Outcome, line: str) -> tuple[TextIO, exits.Exit]:
    """Where a restart's outcome, said as `line`, is said, and the exit that says it: 0 only when hands is running again."""
    match outcome:
        case Restarted():
            return sys.stdout, 0
        case NotRunning() | NotBack():
            return sys.stderr, exits.Failed(1, line)


def restarted(clock: Clock, processes: Processes, home: Home) -> Outcome:
    """Ask the running daemon to start again, and wait for it to be back, or for it to be plain it will not be."""
    outcome = restart(processes, home, clock.wall, lambda: clock.sleep_blocking(LOOK_SECONDS))
    # What the heartbeat said, and how long the restart took or was waited on.
    wide.annotate(outcome=outcome)
    return outcome


def updated(children: Children, processes: Processes, home: Home) -> exits.Exit:
    """`hands update`: bring the code hands runs from up to date, and restart onto it, saying the commit it runs; or the step that failed, unrestarted."""
    clock = children.clock
    prefix = Path(sys.prefix)
    # [LAW:one-source-of-truth] the running hands' own word on the environment it runs from, and its restart starts it
    # again on; one that has stopped beating still runs from it.
    verdict = heartbeat.look(processes, home.status, clock.wall())
    wide.annotate(verdict=verdict)
    match verdict:
        case heartbeat.Up(status=status) | heartbeat.Unresponsive(status=status):
            runs_from = status.runs_from
        # A heartbeat this hands cannot read may be a later hands' own, which the update is what lets it read.
        case (
            heartbeat.NeverRan() | heartbeat.Down() | heartbeat.Stopped() | heartbeat.Refused() | heartbeat.Unreadable()
        ):
            runs_from = None
    wide.annotate(runs_from=None if runs_from is None else str(runs_from))
    with tempfile.TemporaryDirectory(prefix="hands-update-") as work:
        installed = update.install(home, prefix, runs_from, os.environ, Path(work), partial(update.run, children))
    # [LAW:nothing-unseen] each step, the command it ran, and how it exited; the commit installed, or the step that failed.
    match installed:
        case update.Failed(step=step, said=why, ran=ran):
            wide.annotate(steps=ran, failed=step)
            return refused("hands update", 1, f"{step} failed, so hands was not restarted and runs as it did: {why}")
        case update.Unfinished(target=target, sha=sha, step=step, said=why, ran=ran):
            wide.annotate(steps=ran, sha=sha, failed=step)
            return refused(
                "hands update",
                1,
                f"{step} failed, so hands was not restarted, but {named(target)} at {sha} is installed: what starts from hands' environment now, its hooks and its next start, is {named(target)}'s, short of what {step} installs, beside a running hands that is not; `hands update` again finishes it: {why}",
            )
        case update.Installed(target=target, sha=sha, ran=ran, advised=advised):
            wide.annotate(steps=ran, sha=sha, went_past=advised)
            for each in advised:
                print(f"hands update: {each.step}: {each.said}", file=sys.stderr)
    print(
        f"installed hands, its fritter, and the brain's Claude Code from {named(target)} at {sha}; restarting hands onto it",
        flush=True,
    )
    answer = detach(clock)
    outcome = restarted(clock, processes, home)
    line = said(outcome, clock.wall())
    out, ended = answered(outcome, line)
    match outcome:
        # [LAW:one-source-of-truth] the run's own word on where it runs from, so the commit is said only of a run on it.
        case Restarted(status=heartbeat.Status(runs_from=Path() as runs_from)) if (
            runs_from.resolve() == prefix.resolve()
        ):
            line = f"{line} It runs {named(target)} at {sha}."
        case Restarted(status=heartbeat.Status(runs_from=runs_from)):
            # A hands started from elsewhere, a checkout's `uv run hands run`, restarts on what it ran, not on what was updated.
            line = f"{line} It runs from {runs_from or 'an environment it does not name'}, not from {prefix}, where {named(target)} at {sha} is installed."
            out, ended = sys.stderr, exits.Failed(1, line)
        case NotRunning() | NotBack():
            pass
    wide.annotate(runs_updated=ended == 0)
    return told(line, out, ended, answer)


def told(line: str, out: TextIO, ended: exits.Exit, answer: Callable[[int], bool]) -> exits.Exit:
    """Say `line` on `out`, and give the caller still waiting on the detached command `ended`'s exit; `ended`."""
    try:
        print(line, file=out, flush=True)
    except OSError as error:
        # The brain read the command's output, and the restart has ended it: a pipe closed, or a terminal hung up. The
        # line is the event's alone, and Python's own flush at exit would raise again into the same end.
        wide.annotate(told=False, untold=str(error))
        os.dup2(os.open(os.devnull, os.O_WRONLY), out.fileno())
    else:
        wide.annotate(told=True)
    # Whether the caller was still waiting to exit with it: one the restart ended was not.
    wide.annotate(exit_taken=answer(exits.code_of(ended)))
    return ended


def named(target: update.Target) -> str:
    """What an update brought current, as it is said."""
    match target:
        case update.Tool():
            return "master"
        case update.Checkout(root=root):
            return f"the checkout {root}"


def refused(speaker: str, code: Literal[1, 2, 3], why: str) -> exits.Failed:
    """Say on stderr, as `speaker`, why a command failed, and fail it in those words: [LAW:one-source-of-truth] what it
    printed and what its hands.command event records are one string."""
    print(f"{speaker}: {why}", file=sys.stderr)
    return exits.Failed(code, why)


def audit_log_of(clock: Clock, home: Home) -> audit.AuditLog:
    """The audit log of `home`, on the wall clock: every command's events, and a run's, land in the one log."""
    return audit.AuditLog(home.audit, clock=clock.wall)


def login(
    children: Children, home: Home, pin: pinned.Pin, machine: configdir.Machine, method: "Method", record: audit.Record
) -> exits.Exit:
    # Imported here, so that no other command loads the brain's process and its aiohttp.
    from hands.brain.configdir import Unstartable
    from hands.brain.process import LoginFailed, NotLoggedIn, select_billing, starting_settings
    from hands.brain.process import login as brain_login
    from hands.core.wire import Direct

    # [LAW:nothing-unseen] a login is a unit of work: the login asked for, whether it wrote the brain's settings, whether
    # it took Claude Code's first run, and the account it ended on.
    with wide.unit("brain.login", record, wide.begun(children.clock)):
        wide.annotate(asked=method)
        try:
            with during_setup(children.clock, home, record) if home.application else nullcontext() as owner:
                if owner:
                    raise LoginFailed("Hands is busy. Finish setup or quit voice before changing its login.")
                # Before any run of Claude Code on this home, so that none ever syncs the account's skills or plugins.
                wide.annotate(settings_written=starting_settings(home.brain))
                if home.application:
                    select_billing(home.brain, method)
                signed = brain_login(children, home.brain, pin, machine, Direct(), os.environ, method)
        except (LoginFailed, NotLoggedIn, Unstartable, OSError) as error:
            wide.fail(type(error).__name__)
            return refused("hands login", 1, str(error))
        except KeyboardInterrupt:
            wide.fail("interrupted")
            return refused("hands login", 1, "interrupted")
        wide.annotate(first_run=signed.first_run, account=signed.account.billing)
    print(f"the brain at {home.brain} is logged in as {signed.account}")
    print("a hands already running started its brain on the login before: restart it to start the brain on this one")
    return 0


def install_fritter(clock: Clock, home: Home, record: audit.Record) -> exits.Exit:
    # [LAW:nothing-unseen] an install is a unit of work: the fritter it copied from, where it put it and the claude
    # beside it, and whether PATH finds that claude.
    with wide.unit("fritter.install", record, wide.begun(clock)):
        wide.annotate(packaged=wrapper.PACKAGED)
        if home.application:
            detail = "Open Hands in Applications and connect Terminal commands in setup."
            wide.fail(detail)
            return refused("hands install-fritter", wrapper.Installing.BROKEN, detail)
        try:
            installed = wrapper.install(home)
        except (wrapper.Uninstallable, wrapper.Unpackaged) as error:
            wide.fail(str(error))
            return refused("hands install-fritter", wrapper.Installing.BROKEN, str(error))
        wide.annotate(fritter=installed.fritter, shim=installed.shim)
        print(f"copied {wrapper.PACKAGED} to {installed.fritter}")
        print(f"wrote {installed.shim}")
        path = os.environ.get("PATH", "")
        # The install judged on a PATH that finds it first: whatever the caller's PATH finds after that is its shell's.
        match readiness.shim(home, os.pathsep.join(filter(None, (str(home.bin), path)))):
            case readiness.Ready():
                pass
            case readiness.Missing(detail=detail) | readiness.Unknown(detail=detail):
                # What was found, not its PATH fix: hands' bin was first already, so it is the install that does not work.
                said = f"the claude it wrote does not work with {home.bin} first on PATH: {detail}"
                wide.fail(said)
                return refused("hands install-fritter", wrapper.Installing.BROKEN, said)
        found = readiness.shim(home, path)
        wide.annotate(path_finds_it=isinstance(found, readiness.Ready))
        match found:
            case readiness.Ready(said=said):
                print(said)
                return wrapper.Installing.FOUND
            case readiness.Missing(said=said) | readiness.Unknown(said=said):
                print(said, file=sys.stderr)
                return exits.Failed(wrapper.Installing.UNFOUND, said)


def install_brain(
    clock: Clock, home: Home, pin: pinned.Pin, release: pinned.Source, record: audit.Record
) -> exits.Exit:
    # [LAW:nothing-unseen] an install is a unit of work: the release it pins, the build of it this Mac runs, where it put
    # it, whether it fetched it, and, where it did, why the copy there was not the pin.
    with wide.unit("brain.install", record, wide.begun(clock)):
        wide.annotate(version=pin.version)
        try:
            wide.annotate(build=pin.build(platform.machine()).name)
            installed = asyncio.run(pinned.install(home.brain, pin, release))
        except pinned.Uninstallable as error:
            wide.fail(str(error))
            return refused("hands install-brain", 1, str(error))
        except KeyboardInterrupt:
            wide.fail("interrupted")
            return refused("hands install-brain", 1, "interrupted")
        wide.annotate(claude=installed.path, fetched=installed.fetched, unpinned=installed.unpinned)
        print(
            f"{'fetched' if installed.fetched else 'already there'}: Claude Code {pin.version}, the brain's, at {installed.path}"
        )
        return 0


# How often `hands log` looks for new lines.
LOG_POLL_SECONDS = 0.25


def tail_log(clock: Clock, home: Home, lines: int) -> Literal[0]:
    newest, offset = audit.tail(home.audit, lines)
    # [LAW:nothing-unseen] how many lines the log had to print first, and the log offset following began at.
    wide.annotate(tailed=len(newest), followed_from=offset)
    try:
        # json.dumps escapes C0 controls but writes DEL, C1, U+2028, U+2029, and bidi controls raw; their escapes keep each
        # line JSON, and one line to any reader.
        for line in newest:
            print(line.translate(VISIBLE), flush=True)
        for line in audit.follow(home.audit, offset, lambda: clock.sleep_blocking(LOG_POLL_SECONDS)):
            print(line.translate(VISIBLE), flush=True)
    except KeyboardInterrupt:
        return 0
    except BrokenPipeError:
        # Piped into head, which has read what it wanted. Python's own flush at exit would raise again into the closed pipe.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0
    raise AssertionError("following the audit log ends only when interrupted")


# What a pass of file-tickets counts: the log's lines, those that were no JSON object, the warning and error lines whose
# fields this hands cannot read, the failed units that told again a failure inside them, each warning and error
# sighted, their groups, and what came of each group.
FILED_COUNTS = ("lines", "unreadable", "unparsed", "retold", "sightings", "groups", "filed", "commented", "unchanged")


def file_tickets(children: Children, home: Home, project: Path, epic: str, record: audit.Record) -> exits.Exit:
    """`hands file-tickets`: a ticket in `project`'s backlog for each group of warnings and errors in the audit log that
    no open ticket has, under `epic`, and a comment on the ticket that has one seen again since it was last told.

    A command, not a step of the daemon: hands runs from a uv tool environment and keeps no path to the project whose
    backlog its warnings belong in, so it is run in that project, as lit is.
    """
    # [LAW:nothing-unseen] one unit a pass, every count zero included, and how far back the log reached: a pass with
    # nothing new and one run after its lines rolled off the log read differently.
    with wide.unit("tickets.file", record, wide.begun(children.clock), FILED_COUNTS):
        wide.annotate(project=project, epic=epic)
        found = grouping.read(audit.forwards(home.audit))
        wide.annotate(oldest=found.oldest, newest=found.newest)
        wide.count(
            lines=found.lines,
            unreadable=found.unreadable,
            unparsed=found.unparsed,
            retold=found.retold,
            sightings=sum(len(group.sightings) for group in found.groups),
            groups=len(found.groups),
        )
        ended = asyncio.run(
            _filed(
                backlog.Lit(children, os.environ), project, epic, found.groups, filing.where(home.audit, Path.home())
            )
        )
        if isinstance(ended, exits.Failed):
            wide.fail(ended.why)
    return ended


async def _filed(lit: backlog.Lit, project: Path, epic: str, groups: Sequence[grouping.Group], logs: str) -> exits.Exit:
    """File what `filing` decides for `groups` in `project`'s backlog, one at a time, saying each; the first lit refuses
    stops the pass, and what was filed before it stays filed, which the next pass reads back."""
    try:
        read = await backlog.read_workspace(lit, project)
    except (backlog.LitFailed, Rejected) as failed:
        return refused("hands file-tickets", 1, f"cannot read the backlog: {failed}")
    match read:
        case backlog.Untracked() as untracked:
            return refused("hands file-tickets", 1, f"{project} has no lit backlog to file tickets in: {untracked.why}")
        case backlog.Workspace() as held:
            pass
    under = held.unarchived.get(epic)
    if under is None or under.kind != "epic":
        return refused("hands file-tickets", 1, f"lit keeps no epic {epic} in {project} that it has not archived")
    planned = filing.filings(groups, held)
    unchanged = len(groups) - len(planned)
    wide.count(unchanged=unchanged)
    for each in planned:
        try:
            match each:
                case filing.New(group=group):
                    filed = await backlog.file_ticket(
                        lit,
                        project,
                        epic,
                        under.topic,
                        filing.title(group),
                        filing.description(group, logs),
                        group.label,
                        backlog.Inherited(),
                    )
                    wide.count(filed=1)
                    print(f"filed {filed}: {filing.title(group)}".translate(VISIBLE))
                case filing.Again(ticket=ticket, group=group):
                    # Signed as the session file-tickets is run from, whose work it is.
                    await backlog.comment(lit, project, ticket, filing.comment(group, logs), backlog.Inherited())
                    wide.count(commented=1)
                    print(f"commented on {ticket}: {filing.title(group)}".translate(VISIBLE))
        except backlog.LitFailed as failed:
            return refused("hands file-tickets", 1, str(failed))
    print(
        f"{len(groups)} groups of warnings and errors: {len(planned)} filed or commented, {unchanged} with nothing new"
    )
    return 0


def recall_moments(clock: Clock, home: Home, record: audit.Record, words: Sequence[str], most: int) -> exits.Exit:
    """Print the moments `hands recall` found, one a line, each at the time it happened here."""
    # [LAW:nothing-unseen] a recall is a unit of work: what it was asked, how much of the log it read, and what it found,
    # zeros included.
    with wide.unit(
        "memory.recall", record, wide.begun(clock), ("lines", "unreadable", "moments", "matched", "printed")
    ):
        wide.annotate(words=tuple(words), most=most)
        try:
            found = recall.recall(home.audit, words, most)
        except OSError as error:
            wide.fail(type(error).__name__)
            return refused(
                "hands recall", 1,
                f"Can’t read the history in {home.audit}. Check folder access and try again. "
                "If you’re unsure about a send, check that project’s terminal first.",
            )
        wide.annotate(since=found.since)
        wide.count(
            lines=found.lines,
            unreadable=found.unreadable,
            moments=found.found,
            matched=found.matched,
            printed=len(found.moments),
        )
        if found.found and found.since is not None:
            print(f"History since {found.since.astimezone():%a %d %b %H:%M}")
            if not found.matched:
                print("No matches. Try fewer words or run hands recall to see recent exchanges.")
        elif not found.unmatched_receipt:
            print(
                "No readable exchanges. Check the project terminal for any missing sends."
                if found.unreadable
                else "No conversations yet. Hold right Shift and ask a question, then run hands recall again."
            )
        for moment in found.moments:
            heading = " ".join(moment.heading.split())
            text = " ".join(moment.text.split())
            print(f"{moment.at.astimezone():%a %d %b %H:%M}  {heading} — {text}".translate(VISIBLE))
        if found.unreadable:
            noun = "record" if found.unreadable == 1 else "records"
            print(f"Skipped {found.unreadable} unreadable history {noun}. Some exchanges may be missing.")
        if found.unmatched_receipt:
            print("A receipt has no matching send in this history. Check the project terminal before sending again.")
        elif any(moment.uncertain for moment in found.moments):
            print("Delivery is uncertain. Check that project’s terminal before sending again.")
    return 0


def crashed_before(clock: Clock, processes: Processes, home: Home) -> bool:
    """Whether the last run ended without being stopped: its heartbeat names a pid that is gone, or one whose heartbeat stopped."""
    now = clock.wall()
    match heartbeat.look(processes, home.status, now):
        case (
            heartbeat.Down(status=heartbeat.Status(writer=heartbeat.Run()))
            | heartbeat.Unresponsive(status=heartbeat.Status(writer=heartbeat.Run()))
        ):
            return True
        case heartbeat.Unreadable() as verdict:
            print(f"hands run: not counted as a crash, since {heartbeat.describe(verdict, now)}", file=sys.stderr)
            return False
        case _:
            return False
