"""`hands run`: the daemon, in the foreground of the terminal it was started in.

    uv run hands run                          # on the brain, logged in with `hands login` (hands.daemon.config)

Sessions join through the spool at ~/.hands/spool (the home is HANDS_HOME when
that is set), where the hands plugin's hooks write every hook of a session whether
or not hands runs; its hooks are plugin/hooks/hooks.json.

Every heartbeat rewrites ~/.hands/status.json, which `hands status` and the
menu-bar indicator read. Right Shift held by itself, in any app, is
push-to-talk: held for a moment it opens a turn, released it sends it, and any other key
or click once the turn is open leaves it open; one before then was typing. It needs the Input Monitoring
grant, checked before the run starts. `q` in hands' own terminal quits.
Latency from a turn's end to the first audio out is logged for every turn.
"""

import asyncio
import shlex
import socket
import sys
from collections.abc import AsyncGenerator, Awaitable, Callable, Coroutine, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from functools import partial
from pathlib import Path
from types import TracebackType
from typing import Literal

from loguru import logger
from pipecat.frames.frames import Frame
from pipecat.pipeline.worker import PipelineWorker
from pipecat.workers.runner import WorkerRunner

from hands.brain import configdir, pinned
from hands.brain.asides import AsideKind, Asides
from hands.brain.configdir import Unstartable
from hands.brain.context import EVERY, LINE_TIME, Keeper, Kept, Store
from hands.brain.fork import Newest
from hands.brain.mcp import CallSpans, serve_mcp
from hands.brain.process import Brain, BrainStart, Launch, Station, brain_ended, conversation, workdir
from hands.brain.session import BrainSession, SessionView
from hands.brain.stage import BrainStage
from hands.brain.usage import Usage
from hands.clock import Clock, dashed
from hands.core.attention import Attention
from hands.core.effects import Input, Type
from hands.core.front import FrontUnread, InFront
from hands.core.place import ClientCall, Modality
from hands.core.playback import InterruptedReadings
from hands.core.runningon import FoundOn
from hands.core.session import Runnable, SessionId
from hands.core.wire import (
    UPSTREAM,
    Answered,
    Answering,
    CountTokens,
    Exchanged,
    Heard,
    Observed,
    Reached,
    Received,
    Sent,
    ThroughProxy,
    Unkept,
)
from hands.daemon import preflight, readiness, speech
from hands.daemon.backend import backend
from hands.daemon.config import OwnModel, SampleLines, Settings
from hands.daemon.notify import post_notification
from hands.daemon.starting import (
    CannotStart,
    Ended,
    Failed,
    Failing,
    QuitKey,
    Remedy,
    Start,
    Stop,
    invocation,
    keep_beating,
    start,
)
from hands.sessions import codex, heartbeat, hoststart, panes
from hands.sessions.attention import attention
from hands.sessions.audit import Record
from hands.sessions.authority import Uninterceptable
from hands.sessions.backlog import Lit
from hands.sessions.bound import bound
from hands.sessions.channel import InProcess
from hands.sessions.child import Children
from hands.sessions.connect import host_port
from hands.sessions.delta import Deltas
from hands.sessions.enrollment import HUB_HOST, enrolled, hub_identity, own_host
from hands.sessions.front import read_front
from hands.sessions.hearing import Hearing, hear
from hands.sessions.home import Home
from hands.sessions.hostlink import serve_hosts
from hands.sessions.hostlistener import Listener
from hands.sessions.hostregistry import HostRegistry
from hands.sessions.hostreport import CloseCode, Closing, failed
from hands.sessions.liveness import SWEEP_SECONDS, sweep
from hands.sessions.names import Names, SessionNames
from hands.sessions.overlays import Overlays
from hands.sessions.overview import ReadDetail, selected_reader
from hands.sessions.payload import Rejected
from hands.sessions.processes import Processes
from hands.sessions.proxy import Wire, serve_proxy
from hands.sessions.reader import Reader
from hands.sessions.registry import Sessions
from hands.sessions.reporter import Reporter
from hands.sessions.screen import Screen
from hands.sessions.submissions import AppReceipts, HookReceipts
from hands.sessions.summaries import Summaries
from hands.sessions.tail import Tails
from hands.sessions.terminals import Fritters, PromptWriter, Terminals, type_into
from hands.sessions.upkeep import keeping
from hands.spotify import Catalogue, credentials
from hands.tasks import cancel_and_wait
from hands.threads import off_loop
from hands.voice import memory, voicechoice, voices
from hands.voice.atphone import drive as follow_the_phone
from hands.voice.brain_instruction import brain_instruction
from hands.voice.braindoor import BrainDoor, brain_door
from hands.voice.briefing import as_sent
from hands.voice.clientfront import ClientViews
from hands.voice.clips import Trigger
from hands.voice.conversation import cue_receipt, record_turns
from hands.voice.cpuwhisper import cpu_whisper
from hands.voice.cues import RECEIVED, WORKING, IdleCues, cues
from hands.voice.deskdriver import cpu_models, loaded
from hands.voice.devicechoice import Choices, Off
from hands.voice.directed import DirectedActions
from hands.voice.floor import Floor
from hands.voice.floorcontrol import FloorControl, Move
from hands.voice.gallerypage import Gallery
from hands.voice.library import Library
from hands.voice.listening import Driving, Listening
from hands.voice.miniplayer import MiniPlayer
from hands.voice.modelswitch import Switches
from hands.voice.naming import NAME_INSTRUCTION, NAME_TIMEOUT_SECONDS, keep_naming
from hands.voice.narrator import HeldSummaries, attending, narrate
from hands.voice.phoneaddress import phone_token, tailnet
from hands.voice.phonepage import phone_pages, serve_phone
from hands.voice.pinnedfile import PinnedCache
from hands.voice.pipeline import BuiltVoice, Voice, VoiceConfig, build_remote_voice, build_voice
from hands.voice.player import Player
from hands.voice.playerpage import PlayerControls
from hands.voice.progress_instruction import EXPLAIN_INSTRUCTION, EXPLAIN_TIMEOUT_SECONDS
from hands.voice.readback import identifier, spoken_name
from hands.voice.refocus import Refocus
from hands.voice.remoteaudio import RemoteAudio
from hands.voice.selection import ConversationSelections
from hands.voice.sessionpicker import SessionPicker
from hands.voice.speech import relay
from hands.voice.summaries import SummaryStore
from hands.voice.summarising import SUMMARIES_TIMEOUT_SECONDS, keep_summarising
from hands.voice.summary import Summariser, aside
from hands.voice.summary_instruction import SUMMARY_INSTRUCTION
from hands.voice.system import SystemChannel, listen, told
from hands.voice.tool import Answer, Tool
from hands.voice.tools import acts, usage_tool
from hands.voice.utterance import Utterances
from hands.voice.wakemodels import WakeModels
from hands.voice.wakeword import Word
from hands.voice.wifi import Wifi
from hands.voice.working import Playing, keep_playing


@dataclass(frozen=True)
class Configured:
    """The configuration a run starts with, and the settings it was read from."""

    voice: VoiceConfig
    settings: Settings


def configured_from(children: Children, home: Home, settings: Settings, checked: preflight.Preflight) -> Configured:
    """The process boundary: the settings the run started on, and what the start's preflight found in the home's files and
    the environment it weighed, which the login is asked in, typed configuration out; CannotStart where hands cannot run
    on them, naming every refusal of the home's files and the environment at once."""
    match checked.verdict:
        case preflight.Refused(refusals=refusals, brain=brain, account=account):
            raise CannotStart(
                preflight.start_refusal((*refusals, *_unlogged(children, settings, home, checked.environment, brain))),
                remedy=Remedy.ACCOUNT if account else Remedy.INSTALLATION,
            )
        case preflight.Startable(brain=brain, voice=kept):
            pass
    try:
        llm = backend(children, settings.config.llm, home, checked.environment, brain)
    except Rejected as error:
        raise CannotStart(str(error), remedy=Remedy.ACCOUNT) from error
    except Unstartable as error:
        raise CannotStart(str(error), remedy=Remedy.ACCOUNT_UNAVAILABLE) from error
    return Configured(
        VoiceConfig(
            llm=llm,
            voice=speech.local_voice(home, kept) if home.application else _fetched(kept),
            personality=settings.config.personality,
            wake=settings.config.wake,
            devices=settings.config.devices,
        ),
        settings,
    )


def _unlogged(
    children: Children, settings: Settings, home: Home, environment: Mapping[str, str], brain: Runnable | None
) -> tuple[str, ...]:
    """Why the brain of a refused start has no login, or that its Claude Code could not be asked, asked wherever its own
    config directory runs one, so a start refused on the home's other files names it too: none where it has one."""
    # [LAW:dataflow-not-control-flow] a stale fritter or shim hides no login lost; a brain whose own settings refuse it
    # is asked nothing, since the run that asks would load what they keep out.
    if brain is None:
        return ()
    try:
        backend(children, settings.config.llm, home, environment, brain)
    except (Rejected, Unstartable) as error:
        return (str(error),)
    return ()


def _fetched(kept: voicechoice.Chosen) -> voicechoice.Chosen:
    """The voice the user kept, once a kept library voice the choice of it would refuse has stopped the process naming
    it, since it would fail at its first utterance instead."""
    try:
        if isinstance(kept, voicechoice.LibraryVoice):
            # The same check the choice made: the cloning model, then the voice's own audio prompt.
            voices.fetched(kept)
    except (Rejected, OSError) as error:
        raise CannotStart(str(error)) from error
    return kept


def _attempted(configure: Callable[[], Configured]) -> Configured | CannotStart:
    """The configuration, or why hands cannot start on the settings, as a value the readiness check can say."""
    try:
        return configure()
    except CannotStart as error:
        return error


@dataclass(frozen=True)
class Watch:
    """A background task the model's variant brings to the run, which stops the run if it ends."""

    name: str
    run: Callable[[], Coroutine[object, object, None]]


@dataclass(frozen=True)
class Mind:
    """The pipeline's LLM stage, what the brain runs beside the pipeline, and what answers hands' side questions."""

    llm: BrainStage
    watches: Sequence[Watch]
    # A summariser, given what it is for, its instruction, and how long it has.
    summariser: Callable[[AsideKind, str, float], Summariser]
    # [LAW:dataflow-not-control-flow] how the brain degrades hands now, as the heartbeat says it (`Brain.degraded`).
    degraded: Callable[[], tuple[heartbeat.Degradation, ...]]
    # What the brain's start found of the model it runs on, which hands says as it starts.
    running_on: FoundOn


async def front_now(
    screen: Screen | None, terminals: Terminals, processes: Processes, sessions: Sessions, environment: Mapping[str, str]
) -> InFront:
    """What is in front on the Mac's screen among the sessions running now."""
    if screen is None:
        return FrontUnread("The hub is headless. This turn has no local screen.")
    running = {
        listing.session.membership.id: (listing.session.membership.pid, identifier(listing))
        for listing in sessions.live()
    }
    return await read_front(screen, terminals, processes, running, environment)


@asynccontextmanager
async def mind(
    clock: Clock,
    start_brain: BrainStart,
    config: VoiceConfig,
    tools: Sequence[Tool[Answer]],
    turn: BrainDoor,
    tail: Callable[[], str],
    front: Callable[[], Awaitable[InFront]],
    modality: Callable[[], Modality],
    opened: Callable[[], Trigger],
    refocus: Refocus,
    through: ThroughProxy,
    wire: Wire,
    store: Store,
    log: Path,
    hands: str,
    record: Record,
    environment: Mapping[str, str],
    next_barge_in: Callable[[], asyncio.Future[InterruptedReadings]],
    aloud: Callable[[], Attention],
    newest: Callable[[SessionView], Newest],
    when_gone: Callable[[ClientCall], asyncio.Future[None]] | None = None,
    call_spans: CallSpans | None = None,
    client_front: Callable[[ClientCall], InFront] | None = None,
    directed: DirectedActions | None = None,
    local_sessions: bool = True,
) -> AsyncGenerator[Mind]:
    """The model for the whole conversation: the brain's process, started by `start_brain`, the MCP server it reaches hands
    through, the stage that speaks for it from the wire, the keeper of its context, and what answers hands' side questions.
    The brain is served hands' own `tools`, and the one that reads its usage, through the voice `turn`, and each call is
    its event."""
    llm = config.llm
    spans = call_spans if call_spans is not None else CallSpans()
    talk = conversation(llm.config_dir, SessionId(dashed(clock)))
    # [LAW:one-source-of-truth] which conversation the brain is in, from before it launches: the brain moves it, and
    # everything that reads the brain's traffic reads it.
    session = BrainSession(talk.session)
    # The brain is behind hands' proxy, so its usage is read off the wire, and it has a tool to ask it with.
    usage = Usage(session.id)
    # [LAW:single-enforcer] one event on every tool the brain is served, the voice's own among them.
    served = turn.serve([*tools, usage_tool(usage)])
    # [LAW:no-silent-failure] what the mind holds is let go of by this one owner, last taken first, however each before
    # it went: a close of the side questions that raises still stops the brain.
    async with AsyncExitStack() as held:
        server = await serve_mcp(clock, [each.tool for each in served], record, spans)
        held.push_async_callback(server.close)
        station = Station(llm.config_dir, workdir(llm.config_dir), llm.model, through, environment)
        try:
            up = await start_brain(
                Launch(
                    station,
                    llm.account,
                    brain_instruction(log, llm.config_dir, hands, config.personality, local_sessions=local_sessions),
                    server.config(),
                    talk,
                    llm.brain,
                ),
                session,
                clock,
                record,
            )
        except Unstartable as error:
            # hands runs on no brain it could not start: its start is refused, saying why.
            raise CannotStart(str(error)) from error
        brain = up.brain
        held.push_async_callback(brain.stop)
        # [LAW:single-enforcer] everything hands asks in the background is asked here, as a /btw forked from the
        # brain's newest main turn: nothing but the user's turns is ever typed into the brain.
        # The brain's newest main turn from the one the run before a restart handed until the brain sends one, and what this
        # run hands on: the newest heard while `Kept` is joined to the wire (`Carried.newest`).
        asides = Asides(clock, through, newest(session), record)
        held.push_async_callback(asides.close)
        stage = BrainStage(
            brain,
            served,
            tail,
            refocus,
            front,
            modality,
            opened,
            record,
            spans,
            next_barge_in,
            aloud,
            clock,
            when_gone,
            client_front,
            directed,
        )
        keeper = Keeper(clock, partial(asides.ask, AsideKind.LINE, within=LINE_TIME), store, EVERY, record)
        with wire.joined(Kept(stage, keeper, asides, brain, usage)):
            watches = (
                Watch("the brain", lambda: outlived(brain)),
                Watch("the brain's turns", stage.ask_each),
                Watch("the brain's context", keeper.keep_asking),
            )
            # A summary is as long as its reply makes it: only its time is the summary's own.
            # The brain's stage notes each turn of the user's itself, as it types it.
            yield Mind(
                stage,
                watches,
                lambda kind, instruction, timeout: aside(partial(asides.ask, kind), instruction, timeout),
                brain.degraded,
                up.running_on,
            )


async def outlived(brain: Brain) -> None:
    # [LAW:no-silent-failure] a brain that ends while hands runs leaves every question unanswered, so it stops the run.
    raise RuntimeError(f"{brain_ended(await brain.exited())} while hands was running")


async def run(
    configure: Callable[[preflight.Preflight], Configured],
    survey: Callable[[Configured | CannotStart], None],
    processes: Processes,
    children: Children,
    terminals: Terminals,
    fritters: Fritters,
    screen: Screen | None,
    start_brain: BrainStart,
    home: Home,
    heart: heartbeat.Heart,
    record: Record,
    degraded: Callable[[], tuple[heartbeat.Degradation, ...]],
    stop: Stop,
    after_crash: bool,
    environment: Mapping[str, str],
    pin: pinned.Pin,
    machine: configdir.Machine,
    run_start: Start,
    own: OwnModel,
    listening: Listening,
    driving: Driving,
    newest: Callable[[SessionView], Newest],
) -> Ended:
    """[LAW:effects-at-boundaries] `children` runs the run's children, and its clock is the one clock every part of the
    run reads time, ids, and randomness from: the run's clock is its children's, the parties handed in built on them,
    its terminals, its screen and its configure, are on it too, and the brain's start makes its own on it, so no part of
    the run is on another.

    [LAW:one-source-of-truth] `listening` and `driving` are the one owner of the desk's listening mode
    (`hands.voice.listening.ListeningModes`), made before the run so a restart reads the mode last chosen whatever the run
    reached: the tools and the pages read and ask through `listening`, and the desk's driver, handed `driving`, steps the
    mode the run starts in and every one after.
    """
    clock = children.clock
    voice: Voice | BuiltVoice[RemoteAudio] | None = None
    # [LAW:single-enforcer] one owner lets go of all the run took, in reverse, whichever step of taking it raised: a run
    # that raised still lets go of the socket and of every permission hook waiting on it.
    async with AsyncExitStack() as held:
        # What each turn changed in the repository it ran in, which no transcript record need name.
        deltas = Deltas(record, environment, children)
        # Before the hooks are served: a turn that finishes while the models load is named once they have.
        # Set by the registry as it changes: the hub's own host reports how its sessions stand then.
        changed = asyncio.Event()
        names = SessionNames(home.spool, clock, lambda sid: sessions.live_session(sid), changed.set)
        typist: Callable[[Type[Input]], Awaitable[None]] = partial(type_into, terminals, fritters)
        hooks = None if home.application else HookReceipts(clock, home.spool, lambda sid: sessions.live_session(sid), typist)
        writer: PromptWriter = (
            AppReceipts(clock, home.spool, lambda sid: sessions.live_session(sid), typist, fritters)
            if hooks is None else hooks
        )
        desktop = None
        if screen is not None and "HOME" in environment:
            desktop = codex.Desktop(
                partial(codex.scan, processes, Path(environment["HOME"])),
                partial(codex.queue_prompt, children=children, environment=environment),
                changed.set,
            )
            watching = asyncio.create_task(codex.follow(desktop, clock, SWEEP_SECONDS), name="Codex Desktop sessions")
            watching.add_done_callback(stopping(stop))
            held.push_async_callback(cancel_and_wait, watching)
        sessions = Sessions(
            desktop=desktop,
            clock=clock,
            record=record,
            changes=deltas,
            names=names,
            typist=typist,
            prepare_prompt=writer.prepare,
            keyboards=partial(panes.keyboards, terminals, processes, environment=environment),
            changed=changed.set,
        )
        # [LAW:single-enforcer] the one reader of Claude Code's statuses and transcripts: on its period, and through now
        # before each turn's hook is applied.
        tails = Tails(sessions)
        reader = Reader(sessions, tails, sessions.apply)
        # The hub's own: what is heard here is at the hub already. Heard from before the models load: what the spool
        # held as this began is past, and is never told.
        hearing = None
        if screen is not None:
            hearing = hear(home, Hearing(
                processes, home, sessions, names, record, reader, lambda: None,
                submitted=hooks.submitted if hooks is not None else None,
            ))
            # [LAW:no-silent-failure] a daemon that hears no hooks would run deaf to every session.
            hearing.task.add_done_callback(stopping(stop))
            _ = held.push_async_callback(cancel_and_wait, hearing.task)
            run_start.heard(spool=home.spool)
        # [LAW:one-type-per-behavior] every host's sessions reach the hub through one Listener, the hub's own among them.
        this_host = own_host(socket.gethostname())
        registry = HostRegistry()
        listener = Listener(this_host, enrolled(home), registry, clock, record)
        selected = selected_reader(registry, listener, clock)
        try:
            identity = hub_identity(clock, home)
        except Rejected as error:
            raise CannotStart(str(error)) from error
        hosts = await serve_hosts(listener, identity, HUB_HOST, home.hub_port)
        held.push_async_callback(hosts.cleanup)
        # [LAW:no-ambient-temporal-coupling] each host is told how the hub ended before the runner waits on its handlers.
        held.push_async_exit(partial(hosts_told, listener, stop))
        admitting = asyncio.create_task(listener.keep_admitting(SWEEP_SECONDS), name="the hosts' admission")
        # [LAW:no-silent-failure] a hub whose admission died would hold its hosts' connections past their enrollment.
        admitting.add_done_callback(stopping(stop))
        held.push_async_callback(cancel_and_wait, admitting)
        # [LAW:one-source-of-truth] every address the hosts' server bound, one for each address family it listens on, as
        # the start's event says them.
        run_start.heard(hosts=tuple(host_port(host, port) for host, port in bound(hosts)), host=this_host)
        wire = Wire(clock, wire_to(record))
        try:
            proxy = await serve_proxy(UPSTREAM, wire.observe, wire.route, clock, environment, home.trust, record)
        except Uninterceptable as error:
            # [LAW:no-silent-failure] the brain reaches the API through hands' proxy or not at all.
            raise CannotStart(f"hands' proxy cannot serve the brain's way to the API: {error}") from error
        held.push_async_callback(proxy.close)
        # The proxy's origin, which the brain's HTTPS_PROXY names with the run's credential, never recorded; and the file
        # its NODE_EXTRA_CA_CERTS names.
        run_start.heard(proxy=proxy.through.origin, trust=proxy.through.trust, upstream=UPSTREAM)
        store = SummaryStore(Summaries(home.summaries))
        # [LAW:one-source-of-truth] one holder of each session's last turn: the narrator fills it, tell_turn reads it.
        held_summaries = HeldSummaries()
        call_spans = CallSpans()
        # [LAW:single-enforcer] one mover of the focus to a session just told of, for the model's stage and tell_turn alike.
        refocus = Refocus(sessions, home, record)
        # [LAW:one-source-of-truth] one owner of where the user is: the voice's triggers move it, set_modality switches it,
        # and the brain's stage reads it.
        floor_control = FloorControl(clock, record)
        client_views = ClientViews(registry, listener.admitted_at, lambda: floor_control.gate.phone_call, clock)
        # [LAW:one-source-of-truth] one queue of the cues owed to silence: the tools, the relay, and the turn's receipt owe
        # them, and the run plays them once its speaker is up and idle.
        idle_cues = IdleCues(clock)
        # [LAW:one-source-of-truth] the one environment the run was handed: the settings' secrets, git's, and the brain's alike.
        read = await start(
            lambda: configured(
                configure, survey, processes, home, pin, machine, environment, sessions, run_start, hearing.caught_up if hearing is not None else None
            ),
            heart,
            sessions.live_count,
            degraded,
            stop,
            clock,
        )
        if read is not None:
            if hearing is not None:
                # [LAW:no-ambient-temporal-coupling] once the first sweep has attached every session already running
                # (`configured`), so the hub's own host's first snapshot holds them all.
                starter = hoststart.on_host(home, clock, terminals, processes, record, environment, sessions.live_members)
                reporter = Reporter(sessions, changed, clock, SWEEP_SECONDS, starter)
                reporting = asyncio.create_task(
                    until_told(
                        report_own(listener, reporter, clock.uuid()),
                        stop,
                        "the hub's own host's reports",
                    ),
                    name="the hub's own host's reports",
                )
                # [LAW:no-silent-failure] a hub whose own sessions stopped reaching it, failed or ended, would run on as
                # though they did.
                reporting.add_done_callback(stopping(stop))
                held.push_async_callback(cancel_and_wait, reporting)
            config = read.voice
            selections = ConversationSelections(
                lambda: call_spans.reply_address().destination, floor_control.when_gone, call_spans.on_selection,
                application=home.application,
            )
            directed = DirectedActions(
                call_spans.reply_address,
                floor_control.when_gone,
                selections.for_destination,
                call_spans.on_readback,
                registry,
                selected,
                listener,
                clock,
                starts=listener,
                sessions=sessions,
                listener=lambda: floor_control.gate.listener,
            )
            player = Player(
                record, call_spans.reply_address, floor_control.when_gone, replaying=directed.replaying
            )
            # [LAW:single-enforcer] one chooser of the voice: the voice tools and the phone's page share its lock, so a
            # hearing or a choice on one never interleaves with the other's in the speaker.
            voice_choices = voices.Voices(
                home, player, partial(speech.fetch_voice, home, clock) if home.application else voices.prepare,
                None if home.application else Library(clock), config.voice, SampleLines(home, read.settings)
            )
            mini = MiniPlayer(clock) if home.application and screen is not None else None
            tools = acts(
                sessions,
                registry.snapshot,
                selected,
                selections.current,
                terminals,
                processes,
                children,
                store,
                home,
                held_summaries,
                floor_control.switch,
                listening if screen is not None else None,
                lambda: floor_control.gate.at_phone,
                config.wake,
                own,
                voice_choices,
                Catalogue(credentials(environment), clock),
                environment,
                record,
                directed,
                local_host=this_host,
                local_sessions=hearing is not None,
                mini=mini,
            )
            # The page's own reads and choices, each the one its tool makes: the same chooser, listening mode, key, model, and speaker.
            # [LAW:single-enforcer] one owner of a switch under way, whether the user asks by voice or on the page.
            switches = Switches(player)
            gallery = Gallery(
                voices=voice_choices, modes=listening if screen is not None else None, desk=floor_control, own=own, switches=switches, wake=config.wake
            )
            # [LAW:no-ambient-temporal-coupling] the model is up before the voice is built around its stage.
            async with mind(
                clock,
                start_brain,
                config,
                tools,
                brain_door(
                    sessions,
                    home,
                    player,
                    refocus,
                    lambda: idle_cues.owe(replace(WORKING, reply_to=call_spans.reply_address().destination)),
                    switches,
                    local_sessions=hearing is not None,
                ),
                (lambda: as_sent(sessions, home)) if hearing is not None else (lambda: "[hands] This hub uses enrolled hosts for session reports. Use session_overview for their current standing."),
                lambda: front_now(screen, terminals, processes, sessions, environment),
                lambda: floor_control.modality,
                lambda: floor_control.opened,
                refocus,
                proxy.through,
                wire,
                store,
                home.audit,
                shlex.join(invocation(home)),
                record,
                environment,
                player.next_barge_in,
                lambda: attention(home),
                newest,
                when_gone=floor_control.when_gone,
                call_spans=call_spans,
                client_front=client_views.front,
                directed=directed,
                local_sessions=hearing is not None,
            ) as minded:
                if mini is not None:
                    mini.bind(minded.llm.desk_busy, minded.llm.desk_turn_id)
                floor = Floor(lambda id: spoken_name(sessions, id), sessions.live_sessions, clock)
                observer_failed = partial(stop_for_failure, stop, "the pipeline observers")

                # [LAW:one-source-of-truth] one source of what degrades hands, for every beat from here on: the brain's own beside the rest.
                disabled = local_audio(config.devices) if home.application else ()

                def degrading() -> tuple[heartbeat.Degradation, ...]:
                    return (*minded.degraded(), *disabled, *degraded())

                async def build() -> Voice | BuiltVoice[RemoteAudio]:
                    if screen is None:
                        whisper = await held.enter_async_context(cpu_whisper(home.root / "whisper", clock, record))
                        return await off_loop(
                            lambda: build_remote_voice(
                                clock, config, minded.llm, floor_control, player, floor, whisper,
                                home.clips, record, observer_failed=observer_failed, session_opened=client_views.opened,
                            ),
                            "the remote voice load",
                        )
                    from hands.voice.vocabulary import Vocabulary

                    vocabulary = Vocabulary(sessions, children, home, environment, record)
                    return await off_loop(
                        lambda: build_voice(
                            clock, config, minded.llm, floor_control, player, floor, vocabulary,
                            home.clips, record, mini=mini,
                            observer_failed=observer_failed, session_opened=client_views.opened,
                        ),
                        "the voice load",
                    )

                voice = await start(
                    build,
                    heart,
                    sessions.live_count,
                    degrading,
                    stop,
                    clock,
                )
                if voice is not None:
                    voice.phone.on_physical_press(directed.capture_press)
                    floor_control.on_desk_capture(directed.desk_capture)
                    floor_control.on_departure(directed.departed)
                    summarise = minded.summariser(AsideKind.SUMMARY, SUMMARY_INSTRUCTION, SUMMARIES_TIMEOUT_SECONDS)
                    listener.name = minded.summariser(AsideKind.NAME, NAME_INSTRUCTION, NAME_TIMEOUT_SECONDS)
                    await converse(
                        clock,
                        registry,
                        selected,
                        voice,
                        processes,
                        children,
                        home,
                        sessions,
                        tails,
                        reader,
                        heart,
                        degrading,
                        stop,
                        after_crash,
                        record,
                        deltas,
                        minded,
                        store,
                        summarise,
                        names,
                        listener.name,
                        held_summaries,
                        idle_cues,
                        driving,
                        config.wake,
                        run_start,
                        environment,
                        gallery,
                        PlayerControls(mini, voice.audio, SessionPicker(home, sessions, registry, this_host))
                        if mini is not None and not isinstance(voice.audio, RemoteAudio) else None,
                    )
    return Ended(None if voice is None else _wall(clock, voice.audio.output().sounded_at), sessions.live_count())


async def hosts_told(
    listener: Listener,
    stop: Stop,
    _kind: type[BaseException] | None,
    raised: BaseException | None,
    _trace: TracebackType | None,
) -> bool:
    """Close every host's connection saying how the hub ended: stopped, which is hands off and silent on its hosts;
    starting again, silent too while a start takes; refused to start, or failed, either of which each host's hooks say,
    as the hub's own do. Never swallows `raised`; raises LookupError for a run that ended untold and unraised."""
    match raised if raised is not None else stop.end:
        case (CannotStart() as refused) | Failed(errors=(CannotStart() as refused,)):
            await listener.close_all(Closing(CloseCode.REFUSED, str(refused)))
        case Failed() as failing:
            await listener.close_all(failed(failing.raised()))
        case BaseException() as error:
            await listener.close_all(failed(error))
        case "restart":
            await listener.close_all(Closing(CloseCode.RESTARTING, "the hub is starting again"))
        case "quit":
            await listener.close_all(Closing(CloseCode.STOPPED, "the hub stopped"))
    return False


async def report_own(listener: Listener, reporter: Reporter, action_scope: str | None = None) -> None:
    """The hub's own host reporting to the Listener in this process, as any host does over the network, until the hub
    ends the connection; whichever of the two raises ends the other."""
    connection = InProcess(action_scope=action_scope, launch_supported=True)
    async with asyncio.TaskGroup() as both:
        _ = both.create_task(listener.serve_own(connection.hub))
        _ = both.create_task(reporter.report(connection.host))


async def configured(
    configure: Callable[[preflight.Preflight], Configured],
    survey: Callable[[Configured | CannotStart], None],
    processes: Processes,
    home: Home,
    pin: pinned.Pin,
    machine: configdir.Machine,
    environment: Mapping[str, str],
    sessions: Sessions,
    run_start: Start,
    caught_up: Callable[[], Awaitable[None]] | None,
) -> Configured:
    """The configuration, once the sessions already running are listed and what hands is missing has been said;
    CannotStart once it has been said, where hands cannot run on the settings."""
    # A restart is back where it was before anything slow: every session with a file and a running process is listed,
    # the files the spool held as hands began kept first. [LAW:no-silent-failure] a hearing that fails first is raised.
    if caught_up is not None:
        await caught_up()
        await sweep(processes, home, sessions, frozenset())
    # [LAW:single-enforcer] the start's one preflight, the same the weighs of an edit call, before the login, the one
    # refusal only a Claude Code can say. [LAW:no-ambient-temporal-coupling] its facts reach the start's event here, on
    # the loop that owns it, never from the thread it ran on.
    checked = await off_loop(partial(preflight.preflight, home, pin, machine, environment), "the start's preflight")
    run_start.heard(**checked.facts())
    read = await off_loop(lambda: _attempted(partial(configure, checked)), "the configuration read")
    # [LAW:single-enforcer] the backend is said as the configuration reached it, never its key or login read twice; and
    # [LAW:dataflow-not-control-flow] every step is said whether or not hands can start, so a start refused on its
    # settings still names each other step it is missing.
    await off_loop(lambda: survey(read), "the readiness check")
    if isinstance(read, CannotStart):
        raise read
    config = read.voice
    # [LAW:nothing-unseen] which settings won is read from the start's event, not re-derived from a shell: the file they came
    # from (None where the home has none and every setting is its default), the collector they name, the
    # model the run reaches and the brain's account, the voice it
    # starts speaking in, the one the user kept or the default, the personality it comes across in, None for hands' own,
    # the wake word the desk listens for in wake word mode, with the model it is heard with, the package's for the word
    # hands ships, and the audio devices config.toml chooses for the desk.
    read_from = read.settings.path(home)
    run_start.heard(
        settings=read_from,
        collector=read.settings.config.collector,
        backend=type(config.llm).__name__,
        model=config.llm.model,
        account=config.llm.account.billing,
        voice=str(config.voice),
        personality=config.personality,
        wake_word=config.wake.phrase,
        wake_word_model=str(config.wake.model),
        input_device=config.devices.input,
        output_device=config.devices.output,
    )
    return read


def local_audio(devices: Choices) -> tuple[heartbeat.Degradation, ...]:
    """The app promises both listening and audible replies on the Mac, even with a working phone."""
    return tuple(
        heartbeat.Degradation("audio-off", f"{device} off", f"the {device} is turned off in Hands audio settings")
        for device, choice in (("microphone", devices.input), ("speaker", devices.output))
        if isinstance(choice, Off)
    )


async def converse(
    clock: Clock,
    hosts: HostRegistry,
    read_detail: ReadDetail,
    voice: Voice | BuiltVoice[RemoteAudio],
    processes: Processes,
    children: Children,
    home: Home,
    sessions: Sessions,
    tails: Tails,
    reader: Reader,
    heart: heartbeat.Heart,
    degraded: Callable[[], tuple[heartbeat.Degradation, ...]],
    stop: Stop,
    after_crash: bool,
    record: Record,
    deltas: Deltas,
    minded: Mind,
    store: SummaryStore,
    summarise: Summariser,
    names: Names,
    name: Summariser,
    held_summaries: HeldSummaries,
    idle_cues: IdleCues,
    modes: Driving,
    wake_word: Word,
    run_start: Start,
    environment: Mapping[str, str],
    gallery: Gallery,
    mini: PlayerControls | None = None,
) -> None:
    """Run the pipeline and what feeds it until the run is told to stop, telling `stop` of whatever fails, the pipeline
    ending on its own among them. The start is ready, and ends, once the pipeline has started."""
    desk = None if isinstance(voice.audio, RemoteAudio) else voice.audio
    pipeline = Startup(desk=desk is not None, packaged=home.application)
    pipeline.watch(voice.worker)
    async def notify(text: str) -> bool:
        if mini is not None:
            mini.player.notice(text)
        return await post_notification(text, children)

    channel = SystemChannel(
        voice.tts, voice.lines, notify if desk is not None else None, record, clock,
        guided=home.application,
    )
    listen(voice, channel, after_crash, minded.running_on)
    record_turns(voice.user_turns, voice.assistant_turns, record)
    cue_receipt(voice.user_turns, lambda reply_to: idle_cues.owe(replace(RECEIVED, reply_to=reply_to)))
    # [LAW:single-enforcer] one owner of the wake word's models and one of the runtime the phone runs them on: the desk and
    # the phone's page ask the same ones, and what they ask for together is fetched once.
    wake_models = WakeModels(home.wake_word, clock)
    runtime = PinnedCache(home.onnx_runtime, clock)

    def beat() -> None:
        # A turn opened with no microphone hears nothing, so it is not listening.
        gate = voice.floor_control.gate
        deaf = desk is not None and desk.deaf and gate.place == "desk"
        # [LAW:no-silent-failure] a microphone config.toml turned off is the user's choice, not a degradation.
        audio_problems = []
        if desk is not None and desk.microphone_lost:
            audio_problems.append(heartbeat.NO_MICROPHONE)
        if modes.wake_unavailable is not None:
            audio_problems.append(heartbeat.Degradation(None, "wake word unavailable", modes.wake_unavailable.readback))
        heart.beat(
            pipeline.state,
            _wall(clock, voice.audio.output().sounded_at),
            sessions.live_count(),
            listening=gate.turn_open and not deaf,
            at_phone=gate.at_phone,
            mode=modes.mode,
            desk_turn=minded.llm.desk_turn,
            degraded=(*audio_problems, *degraded()),
        )

    # [LAW:no-silent-failure] without the ticker no settled burst of progress is heard, without the sweep a dead
    # session stays listed, without the reader no record becomes a step and no status Claude Code sets is heard, without the relay
    # nothing is asked aloud, without the progress player the focus is not heard working, without the narrator no finished turn or ended session is heard, without the summary store no backlog or unheard turn is ever said, without the namer no session is given a name, without the heartbeat the daemon looks dead while it runs, without the memory sampler its memory grows unseen, without the cue player a turn received and hands acting are never heard, without the device follower an unplugged headset leaves it deaf and mute and a device config.toml names is never returned to, without the talk key no turn starts, and without the pipeline nothing is heard or said at all, so any of
    # them failing stops the run where it can be seen: in its terminal, and as down to `hands status` and the indicator.
    stop_if_failed = stopping(stop)

    # First sight of every project a session is already working in: its backlog is said before anyone asks for it.
    for listing in sessions.live():
        store.want(listing.session.membership.cwd)
    overlays = Overlays(home)
    playing = Playing()
    utterances = Utterances(clock, record)
    discover = readiness.discover(processes, home, children, environment) if home.application and desk is not None else None
    background = [
        *(keeping(processes, home, sessions, reader, discover) if desk is not None else ()),
        asyncio.create_task(utterances.keep(), name="the utterances"),
        asyncio.create_task(
            relay(
                sessions,
                utterances,
                voice.worker.queue_frame,
                partial(attending, home, overlays, lambda: attention(home)),
                lambda progress, amount, utterance: playing.put_nowait((progress, amount, utterance)),
                lambda: idle_cues.owe(WORKING),
            ),
            name="the session speech relay",
        ),
        asyncio.create_task(
            keep_playing(
                playing,
                sessions.live_session,
                voice.worker.queue_frame,
                minded.summariser(AsideKind.EXPLANATION, EXPLAIN_INSTRUCTION, EXPLAIN_TIMEOUT_SECONDS),
            ),
            name="the progress player",
        ),
        asyncio.create_task(
            narrate(
                sessions,
                utterances,
                tails,
                voice.worker.queue_frame,
                lambda: attention(home),
                overlays,
                held_summaries,
                changes=deltas,
            ),
            name="the session narrator",
        ),
        asyncio.create_task(
            keep_summarising(clock, store, summarise, record, Lit(children, environment)), name="the summary store"
        ),
        asyncio.create_task(
            keep_naming(
                clock,
                names,
                sessions.live_members,
                name,
                record,
            ),
            name="the namer",
        ),
        asyncio.create_task(keep_beating(beat, heart.period.total_seconds(), clock), name="the heartbeat"),
        *(asyncio.create_task(watch.run(), name=watch.name) for watch in minded.watches),
    ]
    desk_tasks: list[asyncio.Task[None]] = []
    if desk is not None:
        from hands.voice.devices import follow_devices

        background.append(
            asyncio.create_task(memory.Sampler(clock, record).keep_sampling(), name="the memory sampler")
        )
        desk_tasks.append(
            asyncio.create_task(
                follow_devices(clock, pipeline.started, desk, channel.say, record), name="the audio device follower"
            )
        )
        background.extend(desk_tasks)
    for task in background:
        task.add_done_callback(stop_if_failed)

    def after_move(taken: Move) -> None:
        # The move has been made on the gate, as the gate took it, so the tone is the turn's and plays where it is.
        for cue in cues(taken):
            logger.info(cue.line)
            voice.audio.output().cue(cue)
        # The indicator reads the gate from the heartbeat, so the edge is written now rather than at the next beat.
        beat()

    async def taken_at_desk(taken: Move) -> None:
        assert desk is not None
        for fact in told(taken, desk.devices):
            await channel.say(fact)

    async def drive_desk_once_started() -> None:
        # [LAW:no-ambient-temporal-coupling] a move reads the devices, which are known once the pipeline has opened
        # its streams; the desk is driven from then on.
        await pipeline.started.wait()
        from hands.voice import eventtap, talkkey
        from hands.voice.atdesk import serve_desk
        from hands.voice.keys import desk_tapped, tapped

        def ready_at_desk() -> None:
            pipeline.hearing.set()
            if modes.wake_unavailable is not None:
                beat()

        assert desk is not None
        await serve_desk(
            floor_control=voice.floor_control,
            modes=modes,
            tapped=partial(tapped, tap=partial(eventtap.tap, side=talkkey.side(home.root))) if home.application else desk_tapped,
            ready=ready_at_desk,
            microphone=desk.input(),
            speaker=desk.output,
            models=wake_models,
            word=wake_word,
            taken=taken_at_desk,
            wake_refused=partial(channel.say, reply_to="desk"),
            moved=after_move,
            beat=beat,
            record=record,
            clock=clock,
        )

    async def answer_the_phone_once_started() -> None:
        # As for push-to-talk: a call is taken once the pipeline is up to hear it.
        await pipeline.started.wait()

        async def cue_the_phone() -> None:
            while True:
                # The phone made the move on the gate as it arrived, in order with its audio.
                after_move(await voice.phone.moves.get())

        try:
            # The token every page and `hands phone` share, made once here if no run has made it.
            token = phone_token(clock, home)
            # [LAW:no-silent-failure] the phone's turn detector is loaded before its page is answered, as the desk's is before it hears:
            # one that cannot be is the run's failure, and never a wake that fails as it is heard.
            # Any of them failing ends the others, and the phone task with them.
            async with (
                (
                    cpu_models(clock, voice.phone.audio_in_sample_rate, record)
                    if desk is None else loaded(clock, voice.phone.audio_in_sample_rate, record, "phone.loaded")
                ) as turn_detector,
                asyncio.TaskGroup() as phone_tasks,
            ):
                phone_tasks.create_task(
                    follow_the_phone(clock, voice.floor_control, voice.phone, turn_detector, record),
                    name="the phone's turns",
                )
                phone_tasks.create_task(
                    serve_phone(
                        clock,
                        phone_pages(
                            clock,
                            hosts,
                            children,
                            voice.phone,
                            minded.llm,
                            voice.worker.queue_frame,
                            store,
                            home.audit,
                            token,
                            record,
                            environment,
                            gallery,
                            wake_models,
                            runtime,
                            read_detail=read_detail,
                            mini=mini,
                            wifi=Wifi(clock, started=heart.started_at.isoformat())
                            if home.application else None,
                        ),
                        home,
                        partial(tailnet, children, home),
                        record,
                        listening=pipeline.phone.set,
                    ),
                    name="the phone's page",
                )
                phone_tasks.create_task(cue_the_phone(), name="the phone's cues")
        finally:
            await voice.phone.stop()

    async def cue_silence_once_started() -> None:
        # As for push-to-talk: a cue is played on a stream the pipeline has opened, so what is owed before then waits.
        await pipeline.started.wait()
        await idle_cues.keep_playing(voice.audio.output(), record)

    async def ready_once_started() -> None:
        for event in pipeline.required:
            await event.wait()
        beat()
        run_start.ended(record, None)

    readying = asyncio.create_task(ready_once_started(), name="the start's end")
    readying.add_done_callback(stop_if_failed)
    background.append(readying)
    cueing = asyncio.create_task(cue_silence_once_started(), name="the cues for silence")
    cueing.add_done_callback(stop_if_failed)
    background.append(cueing)
    if desk is not None:
        desk_trigger = asyncio.create_task(drive_desk_once_started(), name="the desk's trigger")
        desk_trigger.add_done_callback(stop_if_failed)
        background.append(desk_trigger)
        desk_tasks.append(desk_trigger)
    phone = asyncio.create_task(answer_the_phone_once_started(), name="the phone")
    phone.add_done_callback(stop_if_failed)
    background.append(phone)
    if desk is not None:
        logger.info("hold Right Shift to talk, release to send. Triple tap Right Command for the wake word, Right Shift for conversation mode.")
    if desk is not None and sys.stdin.isatty():
        from hands.voice.keys import drive_quit

        quit_key = asyncio.create_task(drive_quit(lambda: stop.tell(QuitKey())), name="the terminal quit floor_control")
        quit_key.add_done_callback(stop_if_failed)
        background.append(quit_key)
        logger.info("q: quit.")
    # The run's own signal handler stops the pipeline, so Pipecat installs none of its own.
    runner = WorkerRunner(handle_sigint=False, handle_sigterm=False)
    pipeline_run = asyncio.create_task(until_told(runner.run(voice.worker), stop, "the pipeline"), name="the pipeline")
    # [LAW:no-ambient-temporal-coupling] added before the wait below adds its own, so a pipeline that ended on its own is
    # told, first, before any teardown, and a Ctrl-C or an edit during the teardown is listed after it.
    pipeline_run.add_done_callback(stop_if_failed)
    quitting = asyncio.create_task(stop.wait())
    try:
        await asyncio.wait({pipeline_run, quitting}, return_when=asyncio.FIRST_COMPLETED)
        # A run told to stop takes no more turns: push-to-talk stops being watched before the pipeline tears down, not after.
        if desk_tasks:
            await cancel_and_wait(desk_tasks[0], *desk_tasks[1:])
        await cancel_and_wait(phone)
        # [LAW:no-ambient-temporal-coupling] the follower holds the streams while it reopens them, and Pipecat's
        # cleanup closes them; the follower is done before the cleanup starts, so the two never hold them at once.
        await runner.cancel("quit")
        # What it raised is told already, by stop_if_failed.
        await asyncio.wait({pipeline_run})
    finally:
        # The pipeline among them: a teardown that raised before it ended leaves nothing running past the run.
        await cancel_and_wait(pipeline_run, quitting, *background)


def stopping(stop: Stop) -> Callable[[asyncio.Task[None]], None]:
    """A task's done callback that tells `stop` the task failed, once it has, and logs what it raised."""

    def stop_if_failed(task: asyncio.Task[None]) -> None:
        if not task.cancelled() and (error := task.exception()) is not None:
            stop_for_failure(stop, task.get_name(), error)

    return stop_if_failed


def stop_for_failure(stop: Stop, what: str, error: BaseException) -> None:
    """Record an essential part of the daemon failing and tell the run to stop."""
    logger.opt(exception=error).error(f"{what} failed; stopping")
    stop.tell(Failing(what, error))


async def until_told(running: Awaitable[None], stop: Stop, what: str) -> None:
    """Await `running`, `what` the run does until it is told to stop: raises where it ended first, having died."""
    await running
    if not stop.told:
        raise RuntimeError(f"{what} ended without being told to stop")


def wire_to(record: Record) -> Callable[[Observed], None]:
    """What the daemon keeps of the wire: one audit line per exchange, the wide record of the proxy's work."""

    def observe(observed: Observed) -> None:
        match observed:
            case Exchanged(kind=CountTokens(), reply=Reached(status=200, body=Answered() as answer) as response) if (
                isinstance(count := answer.field("input_tokens"), int)
            ):
                record(replace(observed, reply=replace(response, body=Answered({"input_tokens": count}))))
            case Exchanged(reply=Reached() as response) if response.status >= 400 or isinstance(response.body, Answered):
                # [LAW:effects-at-boundaries] The brain still gets the failure as sent. The audit keeps status
                # and timing without a provider error body that could identify the account.
                record(replace(observed, reply=replace(response, body=Unkept())))
            case Exchanged():
                record(observed)
            case Sent() | Heard() | Answering():
                # Heard as it happens by what speaks from the wire; the exchange's line already holds the request's kind and the whole reply.
                pass
            case Received():
                # Its headers carry the credentials it was sent with: what side questions fork from, never written down.
                pass

    return observe


class Startup:
    """[LAW:one-source-of-truth] The first running heartbeat and the start event have one gate.
    The packaged desk already owns the key. Its hearing opens inside the actual tap's lifetime."""

    def __init__(self, *, desk: bool, packaged: bool) -> None:
        self.started = asyncio.Event()
        self.phone = asyncio.Event()
        self.hearing = asyncio.Event()
        self.required = [self.started]
        if packaged or not desk:
            self.required.append(self.phone)
        if packaged and desk:
            self.required.append(self.hearing)

    @property
    def state(self) -> Literal["starting", "running"]:
        return "running" if all(event.is_set() for event in self.required) else "starting"

    def watch(self, worker: PipelineWorker) -> None:
        @worker.event_handler("on_pipeline_started")
        async def started(_worker: PipelineWorker, _frame: Frame) -> None:
            self.started.set()


def _wall(clock: Clock, instant: float | None) -> datetime | None:
    """A monotonic instant as the wall-clock time a reader of the heartbeat can compare with its own."""
    return None if instant is None else clock.wall() - timedelta(seconds=clock.now() - instant)
