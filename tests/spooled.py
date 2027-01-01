"""Hooks as the plugin's script spools them, written by the test's own process, and hands hearing them with `hear`, on
the real spool and its kqueue: each record is appended as the script appends it, staged in the spool and its staged
file removed once it is in, which is the change that wakes hands."""

import asyncio
import itertools
import json
import os
import select
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from fakeprocesses import FakeProcesses, Running, processes

from hands.core.events import Prompted
from hands.sessions.appended import Position
from hands.sessions.audit import Entry, Record
from hands.sessions.hearing import Hearing, hear
from hands.sessions.home import Home
from hands.sessions.names import Naming, Unnamed
from hands.sessions.processes import Processes
from hands.sessions.reader import Reader
from hands.sessions.registry import Sessions
from hands.sessions.spool import EVENTS, REPLIES
from hands.sessions.tail import Tails
from hands.sessions.wide import WideEvent

# The claude process every hook here is spawned by, running in the fake table hands reads.
CLAUDE = 4242


def running() -> FakeProcesses:
    """The process table every hook here is heard against: its claude, running since long before anything is written."""
    return processes(Running(CLAUDE))


def append(home: Home, session: str, *records: Mapping[str, object]) -> None:
    """Records appended to the session's file as the script appends one: a newline either side, staged in the spool
    and removed once it is in. Several are appended at once, so hands reads them together."""
    home.spool.mkdir(parents=True, exist_ok=True)
    staged = home.spool / f".{os.getpid()}.line"
    _ = staged.write_text("".join(f"\n{json.dumps(record)}\n" for record in records))
    with (home.spool / f"{session}{EVENTS}").open("a") as events:
        _ = events.write(staged.read_text())
    staged.unlink()


# The number of each FIFO made here, as the script's pid names its own.
_FIFOS = itertools.count()


@dataclass
class Waiting:
    """A PermissionRequest hook waiting on its FIFO, as the script waits: the FIFO open to read and write, so hands'
    answer reaches it and an open of it never waits."""

    home: Home
    session: str
    reply: Path
    descriptor: int

    @classmethod
    def made(cls, home: Home, session: str) -> "Waiting":
        """A FIFO made in the spool and opened, as the script makes one before it spools its request."""
        home.spool.mkdir(parents=True, exist_ok=True)
        # Named apart from every other, as the script's is by its pid: never one a hook still waits on.
        fifo = home.spool / f"{session}.{next(_FIFOS)}{REPLIES}"
        os.mkfifo(fifo)
        return cls(home, session, fifo, os.open(fifo, os.O_RDWR | os.O_NONBLOCK))

    async def printed(self) -> str:
        """What the hook prints once hands answers: the one line written to its FIFO, without its newline."""
        loop = asyncio.get_running_loop()
        read = b""
        while not read.endswith(b"\n"):
            ready = loop.create_future()
            loop.add_reader(self.descriptor, ready.set_result, None)
            try:
                await ready
            finally:
                _ = loop.remove_reader(self.descriptor)
            read += os.read(self.descriptor, 65536)
        self._gone()
        return read.decode().removesuffix("\n")

    def unanswered(self) -> bool:
        """Whether nothing has been written to its FIFO yet: the hook still waits."""
        # Darwin's FIONREAD reports zero even for a readable O_RDWR FIFO.
        readable, _, _ = select.select([self.descriptor], (), (), 0)
        return not readable

    def kill(self) -> None:
        """Killed as Claude Code kills it at an Esc, or as its session exits: its TERM trap spools that it went unheard."""
        self._gone()
        append(self.home, self.session, self.unheard())

    def unheard(self) -> Mapping[str, object]:
        """The record its TERM trap spools as it is killed."""
        return {"unheard": self.reply.name}

    def gone(self) -> None:
        """Gone without a word of its own yet: its FIFO closed and removed, as its TERM trap leaves it."""
        self._gone()

    def _gone(self) -> None:
        os.close(self.descriptor)
        self.reply.unlink(missing_ok=True)


def record(payload: Mapping[str, object], waiting: Waiting | None, pid: int = CLAUDE) -> Mapping[str, object]:
    """The record the script spools for a hook, `waiting` its PermissionRequest's FIFO."""
    reply = None if waiting is None else waiting.reply.name
    return {"pid": pid, "fritter": None, "reply": reply, "title": None, "hook": payload}


def spool(
    home: Home,
    payload: Mapping[str, object],
    *,
    pid: int = CLAUDE,
    fritter: str | None = None,
    title: Mapping[str, object] | None = None,
) -> Waiting | None:
    """Spool one hook as the script does: a PermissionRequest's FIFO made and opened before its request is written, and
    returned waiting on it; None for every other hook, which waits on nothing. `title` is what a prompt hook did with a
    name hands left for it, as the script writes it."""
    session = str(payload["session_id"])
    waiting = Waiting.made(home, session) if payload["hook_event_name"] == "PermissionRequest" else None
    reply = None if waiting is None else waiting.reply.name
    append(home, session, {"pid": pid, "fritter": fritter, "reply": reply, "title": title, "hook": payload})
    return waiting


@dataclass
class Listening:
    """A hands hearing the spool of `home`: every hook it heard is one `hook` event in `recorded`, and `recording` is set
    as each event is."""

    home: Home
    sessions: Sessions
    recorded: list[Entry]
    recording: asyncio.Event

    def heard(self) -> int:
        return len([entry for entry in self.recorded if isinstance(entry, WideEvent) and entry.event == "hook"])

    async def until(self, done: Callable[[], bool]) -> None:
        """Return once `done` holds, looked at as each event is recorded; the suite's timeout ends a wait that never does."""
        while not done():
            await self.recording.wait()
            self.recording.clear()

    async def hook(
        self,
        payload: Mapping[str, object],
        *,
        pid: int = CLAUDE,
        fritter: str | None = None,
        title: Mapping[str, object] | None = None,
    ) -> Waiting | None:
        """Spool one hook, and return once hands has heard it."""
        before = self.heard()
        waiting = spool(self.home, payload, pid=pid, fritter=fritter, title=title)
        await self.until(lambda: self.heard() > before)
        return waiting

    async def ask(self, payload: Mapping[str, object]) -> Waiting:
        """Spool a PermissionRequest, and return its hook waiting once hands has heard it."""
        waiting = await self.hook(payload)
        assert waiting is not None, f"{payload['hook_event_name']} waits on nothing"
        return waiting

    async def kill(self, waiting: Waiting) -> None:
        """Kill a waiting hook, and return once hands has heard that it went."""
        before = self.heard()
        waiting.kill()
        await self.until(lambda: self.heard() > before)


def heard_by(
    home: Home,
    sessions: Sessions,
    *,
    names: Naming | None = None,
    record: Record = lambda _entry: None,
    processes: Processes | None = None,
    undelivered: Callable[[], str | None] = lambda: None,
    submitted: Callable[[Prompted, Position], None] | None = None,
    reader: type[Reader] = Reader,
) -> Hearing:
    """What hears the spool of `home` into `sessions`."""
    return Hearing(
        processes if processes is not None else running(),
        home,
        sessions,
        names if names is not None else Unnamed(),
        record,
        reader(sessions, Tails(sessions), sessions.apply),
        undelivered,
        submitted,
    )


@asynccontextmanager
async def listening(
    home: Home,
    sessions: Sessions,
    *,
    names: Naming | None = None,
    record: Record = lambda _entry: None,
    processes: Processes | None = None,
    undelivered: Callable[[], str | None] = lambda: None,
    reader: type[Reader] = Reader,
) -> AsyncGenerator[Listening]:
    """hands hearing the spool of `home` into `sessions`, from what it already holds, until the block ends."""
    recorded: list[Entry] = []
    recording = asyncio.Event()

    def both(entry: Entry) -> None:
        recorded.append(entry)
        record(entry)
        recording.set()

    following = hear(
        home, heard_by(home, sessions, names=names, record=both, processes=processes, undelivered=undelivered, reader=reader)
    )
    try:
        await following.caught_up()
        yield Listening(home, sessions, recorded, recording)
    finally:
        _ = following.task.cancel()
        _ = await asyncio.gather(following.task, return_exceptions=True)
