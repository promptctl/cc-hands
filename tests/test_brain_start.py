"""The brain's start (hands.brain.process.start) on fakes: what it makes its parties on, what it asks of them, and what a
start that does not come up lets go of, wherever it was. The start on the real parties is test_brain.py's, `outside`."""

import asyncio
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Literal

import pytest

from conftest import settled
from fakechildren import Programs
from fakelistener import FakeListener
from fakeprocesses import USER, processes
from fakepseudoterminals import FakePseudoterminals, Shows
from faketerminals import FakePane, FakeServer, FakeTerminals, reached
from hands.brain import pinned
from hands.brain.configdir import Unstartable
from hands.brain.hooklistener import HookListener, Posting
from hands.brain.process import BrainUp, Fresh, Launch, Station, brain_session, held, hold, start, workdir
from hands.brain.session import BrainSession
from hands.clock import Clock
from hands.core.session import PinnedClaude, Runnable, SessionId
from hands.core.tmux import Unanswered
from hands.core.wire import ThroughProxy
from hands.sessions.audit import Entry, Record
from hands.sessions.wide import WideEvent
from hands.sessions.child import Children, NeverStarted
from hands.sessions.pseudoterminal import COLS, ROWS, ClaudeCode
from hands.sessions.terminals import Opened, Unended, Unopened, Watched
from hands.virtualclock import VirtualClock
from hands.voice.backends import Account

SESSION = SessionId("b1")
# The conversation an earlier start left held, which this one resumes.
HELD = SessionId("a0")
# What hands' client of the brain's pane showed before it ended.
SHOWN = "tmux: the brain's session could not be made"

# Each wait of a start before its brain exists, where a test holds it: on a party, or for its brain, on its clock.
type Step = Literal["listening", "ending a session left", "making its session", "starting the client", "waiting for the brain"]


class _Parties:
    """The parties a start makes, each a fake that keeps what it was asked, made on the clock and record the start hands
    their makers, kept in `made_on`: the user's tmux servers, the one the brain's terminal reaches holding a session of
    the brain's that an earlier hands left where `earlier` says, and one made by another the moment that is ended where
    `raced` says, with a tmux on the PATH for the pane's scripts; hands' client of the pane, which shows SHOWN and exits `client`, or runs until it is stopped; a table with no pane's shell
    in it; and a listener. The party at `held_at` holds the start for ever once it reaches it, and says so in
    `reached`."""

    def __init__(self, tmp: Path, monkeypatch: pytest.MonkeyPatch, client: int | None, held_at: Step | None = None, earlier: bool = False, raced: bool = False) -> None:
        self.config_dir = tmp / "brain"
        self.config_dir.mkdir()
        hold(self.config_dir, HELD)
        tmux = tmp / "bin" / "tmux"
        tmux.parent.mkdir()
        tmux.touch(mode=0o755)
        self.environment = {"PATH": str(tmux.parent), "TMUX_TMPDIR": str(tmp / "tmux")}
        # The start's socket dir is made in the test's own temporary directory, where the test can see it go.
        self.temporary = tmp / "tmp"
        self.temporary.mkdir()
        monkeypatch.setattr(tempfile, "tempdir", str(self.temporary))
        self.programs = Programs()
        self.terminals = _Terminals(self, {reached(self.environment, USER): FakeServer([FakePane("%0", 0x10000001, brain_session(self.config_dir))])} if earlier else {})
        self.raced = raced
        self.pseudoterminals = FakePseudoterminals({"/bin/sh": Shows(lambda _asked: SHOWN, client)})
        self.processes = processes()
        self.listener = FakeListener()
        self.held_at = held_at
        self.reached = asyncio.Event()
        self.made_on: list[tuple[Clock, Callable[[WideEvent], None]]] = []
        # The children the start's terminals were made on.
        self.asked_on: list[Children] = []
        self.clients: list[ClaudeCode] = []

    def started(self, clock: Clock, record: Record) -> "asyncio.Future[BrainUp]":
        station = Station(self.config_dir, workdir(self.config_dir), "claude-sonnet-5-5", ThroughProxy("127.0.0.1:1", "the-runs-credential", self.config_dir / "trusted.pem"), self.environment)
        launch = Launch(station, Account("claude.ai", "brain@example.com"), "You are hands.", '{"mcpServers": {}}', Fresh(SESSION, None), Runnable(PinnedClaude(self.config_dir / "claude", pinned.PIN.version), None))
        return asyncio.ensure_future(start(launch, BrainSession(SESSION), clock, record, children_on=self._children_on, terminals_on=self._terminals_on, pseudoterminals_on=self._pseudoterminals_on, processes=self.processes, listen=self._listen))

    def server(self) -> FakeServer | None:
        """The tmux server a `tmux` typed at the brain's terminal reaches, once one listens."""
        return self.terminals.servers.get(reached(self.environment, USER))

    def left(self) -> list[str]:
        """What the start left of all it took, each named: none, once it let go of all of it."""
        listened = bool(self.listener.postings)
        kept = {
            "its listener": listened and not self.listener.let_go,
            "the posting its listener waits on": listened and not self.listener.postings[0].cancelled(),
            "its socket dir": any(self.temporary.glob("hands-brain-*")),
            "hands' client of its pane": any(not client.exit.done() for client in self.clients),
            "its tmux session": (server := self.server()) is not None and any(pane.session == brain_session(self.config_dir) for pane in server.panes),
        }
        return [name for name, left in kept.items() if left]

    async def at(self, step: Step) -> None:
        if step == self.held_at:
            self.reached.set()
            await asyncio.get_running_loop().create_future()

    def _children_on(self, clock: Clock, emit: Callable[[WideEvent], None]) -> Children:
        self.made_on.append((clock, emit))
        return self.programs(clock, emit)

    def _terminals_on(self, children: Children) -> "_Terminals":
        self.asked_on.append(children)
        return self.terminals

    def _pseudoterminals_on(self, clock: Clock, emit: Callable[[WideEvent], None]) -> "_Client":
        self.made_on.append((clock, emit))
        return _Client(self)

    async def _listen(self, posting: asyncio.Future[Posting]) -> HookListener:
        await self.at("listening")
        return await self.listener.listen(posting)


class _Terminals(FakeTerminals):
    """The user's tmux servers, on FakeTerminals, holding the start where its parties say: at its first end of a session,
    the one an earlier hands left, and once its session is made, before tmux has said so."""

    def __init__(self, parties: _Parties, servers: Mapping[Path, FakeServer]) -> None:
        super().__init__(servers)
        self._parties = parties
        self._ended = False

    async def end(self, session: str, environment: Mapping[str, str]) -> Literal["ended", "none"] | Unended | Unanswered:
        # Only the first: the start's own end of its session, as it lets go, is never held.
        if self._ended:
            return await super().end(session, environment)
        self._ended = True
        await self._parties.at("ending a session left")
        ended = await super().end(session, environment)
        if self._parties.raced:
            self.servers.setdefault(reached(environment, USER), FakeServer()).panes.append(FakePane("%9", 0x10000009, session))
        return ended

    async def make(self, session: str, folder: Path, command: Sequence[str], environment: Mapping[str, str], watched: Watched) -> Opened | Unopened | Unanswered:
        made = await super().make(session, folder, command, environment, watched)
        await self._parties.at("making its session")
        return made


class _Client:
    """hands' client of the brain's pane, on FakePseudoterminals, each started kept in its parties' `clients`."""

    def __init__(self, parties: _Parties) -> None:
        self._parties = parties

    async def start(self, argv: Sequence[str], cwd: Path, environment: Mapping[str, str]) -> ClaudeCode | NeverStarted:
        await self._parties.at("starting the client")
        started = await self._parties.pseudoterminals.start(argv, cwd, environment)
        if not isinstance(started, NeverStarted):
            self._parties.clients.append(started)
        return started


async def test_a_start_whose_pane_ends_before_its_brain_comes_up_is_refused_with_what_it_showed_lets_go_of_all_it_took_and_forgets_its_conversation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = VirtualClock()
    parties = _Parties(tmp_path, monkeypatch, 1)
    recorded: list[Entry] = []
    starting = parties.started(clock, recorded.append)
    # The launch looks for its brain until it sees the pane's end, which takes no time.
    await clock.sleeping(0.05)
    await settled()
    clock.advance_to(0.05)
    with pytest.raises(Unstartable, match=f"the brain's tmux session was ended under it while fritter had not started the brain and opened its socket; it showed:\n{SHOWN}"):
        await starting
    # Both its parties made on the one clock and record it was started on, and its tmux servers asked through its children.
    assert (parties.made_on, parties.asked_on) == ([(clock, recorded.append), (clock, recorded.append)], parties.programs.made)
    assert (parties.left(), held(parties.config_dir).exists()) == ([], False)
    [launched] = [entry for entry in recorded if isinstance(entry, WideEvent) and entry.event == "brain.launch"]
    assert (launched.outcome, launched.facts["tmux_session"], launched.facts["pane"], launched.facts["let_go"]) == ("failed", brain_session(parties.config_dir), "ended", HELD)


async def test_a_start_ends_the_session_an_earlier_hands_left_and_makes_the_brains_own_living_as_hands_client_arms_it_to(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    parties = _Parties(tmp_path, monkeypatch, None, held_at="starting the client", earlier=True)
    starting = parties.started(VirtualClock(), lambda _entry: None)
    await parties.reached.wait()
    server = parties.server()
    assert server is not None
    assert ([(pane.id, pane.session) for pane in server.panes], server.watched) == ([("%1", brain_session(parties.config_dir))], {brain_session(parties.config_dir): Watched(COLS, ROWS)})
    starting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await starting


async def test_a_start_that_finds_its_session_made_by_another_as_it_makes_its_own_is_refused_and_leaves_that_one_be(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    parties = _Parties(tmp_path, monkeypatch, None, raced=True)
    with pytest.raises(Unstartable, match=f"the brain's tmux session could not be made: tmux could not make session {brain_session(parties.config_dir)}: duplicate session"):
        await parties.started(VirtualClock(), lambda _entry: None)
    server = parties.server()
    assert server is not None
    assert ([pane.id for pane in server.panes], parties.clients) == (["%9"], [])


@pytest.mark.parametrize("step", ["listening", "ending a session left", "making its session", "starting the client", "waiting for the brain"])
async def test_a_start_cancelled_wherever_it_waits_before_its_brain_exists_leaves_nothing_it_took_and_keeps_its_conversation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: Step) -> None:
    clock = VirtualClock()
    parties = _Parties(tmp_path, monkeypatch, None, held_at=step)
    starting = parties.started(clock, lambda _entry: None)
    if step == "waiting for the brain":
        await clock.sleeping(0.05)
    else:
        reached = asyncio.ensure_future(parties.reached.wait())
        await asyncio.wait({starting, reached}, return_when=asyncio.FIRST_COMPLETED)
        assert reached.done(), starting
    starting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await starting
    # A start only cancelled keeps the conversation it would have resumed, for the next.
    assert (parties.left(), held(parties.config_dir).read_text().strip()) == ([], HELD)
