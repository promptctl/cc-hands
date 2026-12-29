"""`hands host`: a session host's agent. It runs this host's session parts as `hands run` does, the same hook server,
display route, sweep and reader, and reports how each of this host's sessions stands to the hub it joined
(`hands join`). It hears and says nothing: the hub does.

[LAW:one-source-of-truth] a session's standing is computed here, where its every input is: its hooks, Claude Code's
status file and transcripts, and the process table. The hub is told the result.
"""

import asyncio
import sys
from collections.abc import Mapping
from contextlib import AsyncExitStack
from dataclasses import dataclass
from functools import partial

import aiohttp

from hands.clock import Clock
from hands.daemon.starting import LAST_BEAT, STOP_SIGNALS, Ending, keep_beating
from hands.sessions import heartbeat, hoststart
from hands.sessions.audit import Record
from hands.sessions.delivery import Connecting, Delivery, HubRestarting, HubStopped, undelivered
from hands.sessions.enrollment import Joined, read_joined
from hands.sessions.hearing import Hearing, hear
from hands.sessions.home import Home
from hands.sessions.hostlink import connect
from hands.sessions.hostnaming import HostNames
from hands.sessions.liveness import SWEEP_SECONDS, Discover, sweep
from hands.sessions.panes import keyboards
from hands.sessions.payload import Rejected
from hands.sessions.processes import Processes
from hands.sessions.reader import Reader
from hands.sessions.registry import Sessions
from hands.sessions.reporter import Delivering, Reporter, keep_reporting
from hands.sessions.tail import Tails
from hands.sessions.terminals import Fritters, Terminals, type_into
from hands.sessions.upkeep import keeping
from hands.tasks import cancel_and_wait


@dataclass(frozen=True)
class Unstarted:
    """`hands host` would not start: why, in the words its event and its terminal say."""

    why: str


# How `hands host` ended: told to stop, or to start again, or it would not start.
type HostEnded = Ending | Unstarted

UNJOINED = (
    "this host has joined no hub: run `hands enroll NAME` on the hub, then `hands join` here with the code it prints"
)


def host_here(
    clock: Clock,
    processes: Processes,
    home: Home,
    heart: heartbeat.Heart,
    record: Record,
    terminals: Terminals,
    fritters: Fritters,
    environment: Mapping[str, str],
    discover: Discover | None = None,
) -> HostEnded:
    """`hands host` in this process, on a home it holds, until it is told to stop or to start again; how it ended.

    [LAW:no-ambient-temporal-coupling] the first heartbeat goes out before the hooks are served, so a hook posted
    before then is judged a hands starting, which is quiet; the last says stopped, or starting for an agent that starts
    again, written only for an end it was told, so one that failed leaves a heartbeat naming a pid that is gone, which
    is loud."""
    left = _left(home)
    try:
        joined = read_joined(home)
    except Rejected as error:
        # What the last agent left is kept as it was found, for the agent that can read this home's hub again.
        heart.host_beat(heartbeat.Refusal(str(error)), 0, left.hub, left.delivery)
        return Unstarted(str(error))
    if joined is None:
        # Nothing of the home is touched: a home that joined no hub is the run's, or none's.
        return Unstarted(UNJOINED)
    hub = str(joined.address)
    delivering = Delivering(clock, resumed(left, hub))
    heart.host_beat("starting", 0, hub, delivering.now)
    served = asyncio.run(
        serve_host(clock, processes, home, joined, heart, delivering, record, terminals, fritters, environment, discover)
    )
    heart.host_beat(LAST_BEAT[served.ending], served.live, hub, delivering.now)
    return served.ending


def resumed(left: heartbeat.HostAgent, hub: str) -> Delivery:
    """[LAW:one-source-of-truth] where delivery stands as an agent starts on `hub`, the one rule of what outlives its
    start: a hub that said it stopped, or is starting again, is still taken to be, if the last agent reported to that
    hub; anything else, and any hub joined since, is reached for afresh."""
    match left:
        case heartbeat.HostAgent(hub=was, delivery=HubStopped() | HubRestarting() as off) if was == hub:
            return off
        case _:
            return Connecting()


@dataclass(frozen=True)
class Served:
    """How an agent's serving ended, and how many sessions were live as it did."""

    ending: Ending
    live: int


def _left(home: Home) -> heartbeat.HostAgent:
    """What this home's last agent said of its hub, and of delivery there; nowhere, for a home no agent wrote."""
    nowhere = heartbeat.HostAgent(None, Connecting())
    try:
        match heartbeat.read(home.status):
            case heartbeat.Status(writer=heartbeat.HostAgent() as agent):
                return agent
            case _:
                return nowhere
    except (Rejected, OSError) as error:
        # [LAW:no-silent-failure] a heartbeat nothing can read says nothing of the hub, which is said; this one replaces it.
        print(
            f"hands host: the last heartbeat says nothing of the hub, so it is reached for afresh: {error}",
            file=sys.stderr,
        )
        return nowhere


async def serve_host(
    clock: Clock,
    processes: Processes,
    home: Home,
    joined: Joined,
    heart: heartbeat.Heart,
    delivering: Delivering,
    record: Record,
    terminals: Terminals,
    fritters: Fritters,
    environment: Mapping[str, str],
    discover: Discover | None = None,
) -> Served:
    """This host's session parts, and its reporting to the hub `joined` names, until a stop signal."""
    stop = host_stop()
    # Set by the registry as it changes: the Reporter reads the sessions again then.
    changed = asyncio.Event()
    names = HostNames(home.spool, clock, lambda session: sessions.live_session(session),
                      lambda: sessions.live_members(), changed.set, record)
    sessions = Sessions(
        clock=clock,
        record=record,
        typist=partial(type_into, terminals, fritters),
        keyboards=partial(keyboards, terminals, processes, environment=environment),
        changed=changed.set,
        names=names,
        # A host speaks nothing: what a turn told and what was heard are not narrated here, and the hub narrates none
        # of a host's yet (promptctl-devices-so9.rhi). The `applied` event of each still says what the registry decided.
        story_sink=lambda _story: None,
        heard_sink=lambda _heard: None,
    )
    # [LAW:single-enforcer] the one reader of Claude Code's statuses and transcripts here, as in `hands run`.
    tails = Tails(sessions)
    reader = Reader(sessions, tails, sessions.apply)
    starter = hoststart.on_host(home, clock, terminals, processes, record, environment, sessions.live_members)
    reporter = Reporter(sessions, changed, clock, SWEEP_SECONDS, starter, names)
    async with AsyncExitStack() as held:
        hearing = Hearing(processes, home, sessions, names, record, reader, lambda: undelivered(delivering.now))
        following = hear(home, hearing)
        _ = held.push_async_callback(cancel_and_wait, following.task)
        # [LAW:no-ambient-temporal-coupling] every session with a file and a running process is attached before the
        # first snapshot is taken, so the hub is never told a host has none of the sessions it has: the files the spool
        # held as this began are kept first.
        await following.caught_up()
        await sweep(processes, home, sessions, frozenset(), discover)
        client = aiohttp.ClientSession()
        _ = held.push_async_callback(client.close)
        background = [
            asyncio.create_task(
                keep_beating(
                    lambda: heart.host_beat("running", sessions.live_count(), str(joined.address), delivering.now),
                    heart.period.total_seconds(),
                    clock,
                ),
                name="the heartbeat",
            ),
            following.task,
            *keeping(processes, home, sessions, reader, discover),
            asyncio.create_task(
                keep_reporting(partial(connect, clock, client, joined), reporter, delivering, clock, record),
                name="the reporting to the hub",
            ),
        ]
        try:
            await asyncio.wait({stop, *background}, return_when=asyncio.FIRST_COMPLETED)
            for task in [task for task in background if task.done()]:
                # [LAW:no-silent-failure] none of them ends but by being cancelled: one that did is raised.
                task.result()
                raise AssertionError(f"{task.get_name()} ended")
        finally:
            await cancel_and_wait(*background)
        return Served(stop.result(), sessions.live_count())


def host_stop() -> asyncio.Future[Ending]:
    """The first process signal that asks this invocation to quit or restart."""
    loop = asyncio.get_running_loop()
    stop: asyncio.Future[Ending] = loop.create_future()
    # Each ends `hands host` as it ends `hands run`, the restart signal to start it again: the first sent is how it ends.
    for signal_number, ending in STOP_SIGNALS.items():
        loop.add_signal_handler(signal_number, partial(_told, stop, ending))
    return stop


def _told(stop: asyncio.Future[Ending], ending: Ending) -> None:
    if not stop.done():
        stop.set_result(ending)
