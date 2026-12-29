"""User conversations open in Codex Desktop. Only Desktop writes its history or queues messages."""

import asyncio
import re
import sqlite3
from collections.abc import Awaitable, Callable, Mapping
from contextlib import closing
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Protocol

from loguru import logger

from hands.clock import Clock
from hands.core.drafts import Queued
from hands.core.effects import MaybeTyped, NotTyped, Text
from hands.core.session import PromptText, SessionId, identifier
from hands.core.standing import AtRest
from hands.core.summaries import bounded
from hands.sessions.child import Children, NeverStarted, Ran
from hands.sessions.hostdetail import Detail
from hands.sessions.hostreport import AtWork, HostSession
from hands.sessions.payload import Payload, Rejected
from hands.sessions.processes import Processes, StartedAs, Undescribed
from hands.sessions.waitstatus import Exited

_PREFIX = "codex-"


def is_chat(session: str) -> bool:
    return session.startswith(_PREFIX)


READ_ERRORS = (sqlite3.Error, OSError, ValueError, Rejected)


@dataclass(frozen=True)
class Server:
    program: Path
    home: Path
    started: float


@dataclass(frozen=True)
class Chat:
    server: Server
    thread: str
    project: Path
    title: str
    status: str

    @property
    def id(self) -> SessionId:
        return SessionId(f"{_PREFIX}{self.thread}")

    @property
    def name(self) -> str:
        return f"Codex, {self.title}"

    @property
    def label(self) -> str:
        return identifier(self.project, self.name)

    @property
    def active(self) -> bool:
        return self.status == "inProgress"

    @property
    def state(self) -> str:
        return {"inProgress": "working", "failed": "failed", "interrupted": "interrupted"}.get(self.status, "idle")

    def listing(self) -> dict[str, str]:
        return {"id": self.id, "name": self.label, "state": self.state, "mode": "Codex Desktop"}

    def same_target(self, other: "Chat") -> bool:
        # Titles can change automatically during work. A renamed thread still owns its drafts.
        return (self.server, self.thread, self.project) == (other.server, other.thread, other.project)


@dataclass(frozen=True)
class Reading:
    turn: str
    text: str


def _database(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=0.25)


def _threads(server: Server, files: set[Path]) -> list[Chat]:
    # Desktop keeps its writer descriptor open while it owns a loaded thread. A file on disk can be stale.
    locks = server.home / "thread-writer-locks"
    threads = {
        file.stem for file in files if file.parent == locks and file.suffix == ".lock" and not file.name.startswith(".")
    }
    if not threads:
        return []
    with closing(_database(server.home / "state_5.sqlite")) as db:
        _ = db.execute(
            "ATTACH DATABASE ? AS history", ((server.home / "thread_history_1.sqlite").as_uri() + "?mode=ro",)
        )
        # The Desktop app also loads background agents and voice conversations under the same executable.
        rows: list[tuple[str, str, str, str | None]] = db.execute(
            f"""SELECT id, cwd, coalesce(nullif(name,''),title,''), (
                SELECT status FROM history.thread_turns WHERE thread_id=threads.id ORDER BY rollout_ordinal DESC LIMIT 1
            ) FROM threads
            WHERE id IN ({",".join("?" for _ in threads)}) AND archived=0 AND originator='Codex Desktop'
              AND source='vscode' AND (thread_source='user' OR thread_source IS NULL)
            ORDER BY recency_at_ms DESC""",
            tuple(threads),
        ).fetchall()
        return [
            Chat(server, tid, Path(cwd), bounded(" ".join(title.split()), 120) or "Untitled", status or "idle")
            for tid, cwd, title, status in rows
            if Path(cwd).is_absolute()
        ]


def scan(processes: Processes, account: Path) -> list[Chat]:
    """Identify the actual Desktop server, including when it is bundled with ChatGPT."""
    chats: list[Chat] = []
    for process in processes.table().values():
        if process.uid != processes.user or process.terminal is not None:
            continue
        program = processes.program_of(process)
        if isinstance(program, Undescribed):
            started = processes.started_as(process)
            if not isinstance(started, StartedAs):
                continue
            program = started.path
        elif program is None or program.name != "codex":
            continue
        else:
            started = processes.started_as(process)
        if program.name != "codex" or ".app/Contents/Resources/" not in str(program):
            continue
        if isinstance(started, Undescribed):
            raise OSError(started.errno, started.call)
        if not isinstance(started, StartedAs) or "app-server" not in started.arguments:
            continue
        if started.environment.get("HOME") != str(account):
            continue
        files = processes.open_files(process)
        if isinstance(files, Undescribed):
            raise OSError(files.errno, files.call)
        if not files:
            continue
        since = processes.starts({process.pid}).get(process.pid)
        if since is not None:
            for file in files:
                if file.name == "state_5.sqlite":
                    chats.extend(_threads(Server(program, file.parent, since), files))
    return chats


def read(chat: Chat, *, completed: bool = False, answer: str = "") -> Reading | None:
    """Pull public text only, on demand. Never put reasoning or raw tool output in the voice context."""
    with closing(_database(chat.server.home / "thread_history_1.sqlite")) as db:
        turn: tuple[str, str | None] | None = db.execute(
            """SELECT turn_id,final_agent_item_id FROM thread_turns
               WHERE thread_id=? AND (?=0 OR (status='completed' AND final_agent_item_id IS NOT NULL))
               AND (?='' OR turn_id=?) ORDER BY rollout_ordinal DESC LIMIT 1""",
            (chat.thread, completed, answer, answer),
        ).fetchone()
        if turn is None:
            return None
        latest: tuple[str] | None = db.execute(
            """SELECT item_json FROM thread_items WHERE thread_id=? AND turn_id=?
               AND item_type IN ('agentMessage','userMessage') AND (?=0 OR item_id=?)
               ORDER BY rollout_ordinal DESC LIMIT 1""",
            (chat.thread, turn[0], completed, turn[1]),
        ).fetchone()
        if latest is None:
            return None
        item = Payload.parse(latest[0].encode())
        match item.text("type"):
            case "agentMessage":
                message = item.text("text")
            case "userMessage":
                parts = (Payload.of(part, "message part") for part in item.items("content"))
                message = "Last request: " + " ".join(p.text("text") for p in parts if p.text("type") == "text")
            case _:
                return None
        return Reading(turn[0], bounded(message.strip(), 8000))


QueueResult = Queued | NotTyped[Text] | MaybeTyped[Text]


async def queue_prompt(chat: Chat, text: PromptText, children: Children, environment: Mapping[str, str]) -> QueueResult:
    # The bundled command shares Desktop's queue. Resuming here would open a second client on the conversation.
    result = await children.run(
        str(chat.server.program),
        "queue",
        "--thread",
        chat.thread,
        f"--message={text}",
        limit=8.0,
        cwd=chat.server.home,
        env={**environment, "CODEX_HOME": str(chat.server.home)},
    )
    if isinstance(result, NeverStarted):
        return NotTyped(chat.id, Text(text), "Couldn’t start the Codex Desktop queue command")
    if (
        isinstance(result, Ran)
        and result.ending == Exited(0)
        and re.fullmatch(rf"Queued message [\w-]+ for thread {re.escape(chat.thread)}\.", result.out.text().strip())
    ):
        return Queued(chat.id)
    return MaybeTyped(chat.id, Text(text), "Codex didn’t confirm the queue entry")


@dataclass(frozen=True)
class OpenChat:
    chat: Chat
    generation: int

    def report(self) -> HostSession:
        return HostSession(
            self.chat.id,
            self.chat.project,
            self.chat.name,
            AtWork() if self.chat.active else AtRest(),
            str(self.generation),
        )


class Reader(Protocol):
    def __call__(self, chat: Chat, *, completed: bool, answer: str) -> Reading | None: ...


class Conversations(Protocol):
    @property
    def open(self) -> Mapping[SessionId, OpenChat]: ...

    def refresh(self) -> Awaitable[bool]: ...

    def submit(self, chat: Chat, text: PromptText, /) -> Awaitable[QueueResult]: ...

    def detail(
        self, offered: HostSession, *, completed: bool = False, answer: str = ""
    ) -> Awaitable[tuple[Detail, str | None]]: ...


async def follow(desktop: Conversations, clock: Clock, period: float) -> None:
    while True:
        _ = await desktop.refresh()
        await clock.sleep(period)


class Desktop:
    """Keep the identity a listener heard across activity, but retire it when a thread closes or changes hands."""

    def __init__(
        self,
        discover: Callable[[], list[Chat]],
        submit: Callable[[Chat, PromptText], Awaitable[QueueResult]],
        changed: Callable[[], None],
        reader: Reader = read,
    ) -> None:
        self._scan = discover
        self.submit = submit
        self._read = reader
        self._changed = changed
        self._version = 0
        self.open: dict[SessionId, OpenChat] = {}
        self._polling = asyncio.Lock()
        self._failed = False

    async def refresh(self) -> bool:
        """A failed scan leaves the last inventory intact. Only a fresh observation can authorize a send."""
        async with self._polling:
            try:
                chats: list[Chat] = await asyncio.get_running_loop().run_in_executor(None, self._scan)
            except READ_ERRORS as error:
                if not self._failed:
                    logger.warning("Could not list open Codex Desktop conversations: {}", error)
                self._failed = True
                return False
            self._failed = False
            current: dict[SessionId, OpenChat] = {}
            for chat in chats:
                previous = self.open.get(chat.id)
                if previous and chat.same_target(previous.chat):
                    generation = previous.generation
                else:
                    self._version += 1
                    generation = self._version
                current[chat.id] = OpenChat(chat, generation)
            if self.open != current:
                self.open = current
                self._changed()
            return True

    async def detail(
        self, offered: HostSession, *, completed: bool = False, answer: str = ""
    ) -> tuple[Detail, str | None]:
        gone = Detail("gone", "This Codex chat changed or closed."), None
        selected = self.open.get(offered.id)
        if not selected or not offered.same_choice(selected.report()):
            return gone
        try:
            reading = await asyncio.get_running_loop().run_in_executor(
                None, partial(self._read, selected.chat, completed=completed, answer=answer)
            )
        except READ_ERRORS as error:
            logger.warning("Could not read Codex Desktop reply: {}", error)
            return Detail("standing", "Couldn’t read this Codex chat.", membership=offered.generation), None
        current = self.open.get(offered.id)
        if current is None or current.generation != selected.generation:
            return gone
        if reading is None:
            reason = "No matching completed reply." if completed else f"Codex is {current.chat.state}."
            return Detail("standing", reason, membership=offered.generation), ""
        return Detail("update", reading.text, membership=offered.generation), reading.turn
