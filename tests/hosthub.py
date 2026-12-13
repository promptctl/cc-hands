"""An enrolled host reaches the hub's real listener over in-process links."""

import asyncio
from collections import defaultdict
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from pathlib import Path

from hands.core.bearer import bearer
from hands.core.session import SessionId
from hands.sessions.audit import Entry
from hands.sessions.channel import HostEnd, InProcess
from hands.sessions.delivery import NoAnswer, NotAdmitted
from hands.sessions.enrollment import Token, enroll, enrolled
from hands.sessions.home import Home
from hands.sessions.hostlistener import Enrolled, HostOrder, HostReport, Listener
from hands.sessions.hostregistry import HostRegistry
from hands.sessions.hostreport import Closed, HostName, HostSession
from hands.sessions.reporter import Connect
from hands.virtualclock import VirtualClock

HUB = HostName("hub")
PERIOD = 2.0


@dataclass
class Heard:
    """HostReports holding what the Listener handed it, in the hub's order, and waking whoever waits on it."""

    registry: HostRegistry = field(default_factory=HostRegistry)
    reports: list[HostReport] = field(default_factory=list[HostReport])
    losses: list[tuple[HostName, int, Closed]] = field(default_factory=list[tuple[HostName, int, Closed]])
    _told: asyncio.Event = field(default_factory=asyncio.Event)

    def reported(self, report: HostReport) -> None:
        self.registry.reported(report)
        self.reports.append(report)
        self._told.set()

    def lost(self, host: HostName, epoch: int, closed: Closed) -> None:
        self.registry.lost(host, epoch, closed)
        self.losses.append((host, epoch, closed))
        self._told.set()

    def withdrawn(self, host: HostName, epoch: int) -> None:
        self.registry.withdrawn(host, epoch)
        self._told.set()

    async def until(self, holds: Callable[[], bool]) -> None:
        """Once `holds` does, as what the Listener hands it changes: one that never does is ended by the suite's timeout."""
        while not holds():
            self._told.clear()
            await self._told.wait()

    def standing(self, host: HostName) -> dict[SessionId, HostSession]:
        """What the hub holds of `host`: its latest snapshot, and what came after it, in the hub's order."""
        return {
            item.session.id: item.session
            for view in self.registry.snapshot()
            if view.host == host
            for item in view.sessions
        }

    def orders(self, host: HostName) -> list[HostOrder]:
        return [each.order for each in self.reports if each.host == host]


class Hub:
    """The hub's Listener over a store in `root`, and the connections its hosts make to it, each in this process."""

    def __init__(self, root: Path, clock: VirtualClock, *, naming: bool = False) -> None:
        root.mkdir(parents=True)
        self.home = Home(root)
        self.clock = clock
        self.heard = Heard()
        self.entries: list[Entry] = []
        self.listener = Listener(HUB, enrolled(self.home), self.heard, clock, self.entries.append)
        self.channels: defaultdict[HostName, list[InProcess]] = defaultdict(list)
        self.serving: list[asyncio.Future[None]] = []
        # Whether anything answers at the hub's address: a hub that stopped answers nothing.
        self.up = True
        self.naming = naming

    def checking_enrollments(self) -> Coroutine[object, object, None]:
        return self.listener.keep_admitting(PERIOD)

    def enroll(self, host: HostName) -> Token:
        return enroll(self.clock, self.home, host, HUB)

    def connect(self, host: HostName, token: str) -> Connect:
        """How `host` reaches this hub on `token`: refused before any frame where the Listener admits it on none, as
        the hub's server refuses it before the upgrade, telling it nothing of why."""

        async def connected(connection: str) -> HostEnd | NotAdmitted | NoAnswer:
            if not self.up:
                return NoAnswer("nothing answered at the hub")
            match self.listener.admits(host, bearer(token), connection):
                case Enrolled() as admitted:
                    channel = InProcess(action_scope=connection, naming_supported=self.naming)
                    self.channels[host].append(channel)
                    self.serving.append(asyncio.ensure_future(self.listener.serve(admitted, channel.hub)))
                    return channel.host
                case _:
                    return NotAdmitted(f"the hub refused {host}")

        return connected
