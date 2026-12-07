"""The brain's start (hands.brain.process.start) on fakes: what it makes its parties on, what it asks of them, and what a
start that does not come up lets go of, wherever it was. The start on the real parties is test_brain.py's, `outside`."""

import asyncio
import errno
import shlex
import signal
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Literal, override

import fakechildren
import pytest
from conftest import settled, taken
from fakechildren import Programs
from fakelistener import FakeListener
from fakeprocesses import KILL, LAUNCHD, PROC_PID, USER, WATCH, Group, Running, processes
from fakepseudoterminals import Exits, FakePseudoterminals, Hangs, Outlives, Runs
from faketerminals import FakePane, FakeServer, FakeTerminals, reached

from hands.brain import lifeline, pane, pinned
from hands.brain.configdir import Unstartable
from hands.brain.hooklistener import HookListener, Posting
from hands.brain.process import (
    PANE_PROCESS,
    BrainUp,
    Fresh,
    InTmux,
    KilledByHands,
    Launch,
    NeverRan,
    Station,
    Unfinished,
    Unkilled,
    brain_session,
    held,
    hold,
    in_tmux,
    start,
    workdir,
)
from hands.brain.session import BrainSession
from hands.clock import Clock
from hands.core.session import PinnedClaude, Runnable, SessionId
from hands.core.tmux import Unanswered
from hands.core.wire import ThroughProxy
from hands.sessions.audit import Entry, Record
from hands.sessions.child import KILL_GRACE_SECONDS, Children, Ending, Kill, Lost, NeverStarted, Stop, Unreaped, said
from hands.sessions.pseudoterminal import COLS, ROWS, STOP_SECONDS, ClaudeCode
from hands.sessions.startsession import as_from_a_terminal
from hands.sessions.terminals import Opened, SessionEnd, Unended, Unkept, Unopened
from hands.sessions.tmux import NoTmux
from hands.sessions.wide import WideEvent, begun, unit
from hands.virtualclock import VirtualClock
from hands.voice.backends import Account

# [LAW:no-silent-failure] an error the start logs fails the test that did not take it.
pytestmark = pytest.mark.usefixtures("errors")

SESSION = SessionId("b1")
# The conversation an earlier start left held, which this one resumes.
HELD = SessionId("a0")
# The pid of the pane's process tmux makes.
PANE = 4242
# The PATH the brain's station inherits, which the tmux it runs is found on.
PATH = "/opt/tmux/bin"
# The pane's process, as the table has it while it runs, and a lifeline that runs until its stop.
PANE_RUNS = Running(PANE)
HANGS = Hangs()

# Each wait of a start before its brain exists, where a test holds it: on a party, or for its brain, on its clock; and
# the end of the session its stop asks tmux for.
type Step = Literal[
    "listening",
    "ending a session left",
    "starting the lifeline",
    "making the session",
    "waiting for the brain",
    "ending the session",
]


class _Parties:
    """The parties a start makes, each a fake that keeps what it was asked, made on the clock and record the start hands
    their makers, kept in `made_on`: the user's tmux servers, on fake terminals, which hold no session of an earlier
    hands' to end, or the one it left where `left`, and make the brain's session as `made` says, its pane running the
    pane's process `pane` (none where None, as one already gone as tmux answers), which the session's end hangs up, or
    which refuse that end with `unended`, where it is given; the lifeline, which runs as `lifeline` says, and says its trap is
    set as it starts where `armed`; the processes; and a listener. Where `ran`, the pane takes the workspace's claim as
    tmux makes its session, as a pane that ran does. What the start did is kept in `did`, oldest first, and which of
    hands' words to the pane the workspace held as the session was ended in `told`. The party at `held_at` holds the
    start once it reaches it, and says so in `reached`, until the test sets `released`."""

    def __init__(
        self,
        tmp: Path,
        monkeypatch: pytest.MonkeyPatch,
        held_at: Step | None = None,
        made: Literal["kept", "exits unattached"] | Unopened | Unanswered = "kept",
        pane: Running | None = PANE_RUNS,
        lifeline: Runs = HANGS,
        ran: bool = False,
        armed: bool = True,
        left: bool = False,
        unended: str | None = None,
    ) -> None:
        self.config_dir = tmp / "brain"
        self.config_dir.mkdir()
        hold(self.config_dir, HELD)
        self.inherited = {"PATH": PATH, "TMUX_TMPDIR": str(tmp / "tmux"), "HF_TOKEN": "hands-own"}
        # The start's socket dir is made in the test's own temporary directory, where the test can see it go.
        self.temporary = tmp / "tmp"
        self.temporary.mkdir()
        monkeypatch.setattr(tempfile, "tempdir", str(self.temporary))
        self.programs = Programs({})
        self.tmux = _Tmux(self)
        if left:
            self.tmux.servers[self.socket] = FakeServer([FakePane("%1", 1, brain_session(self.config_dir), pid=1001)])
        self.terminals = FakePseudoterminals({"/bin/sh": lifeline})
        self.processes = processes()
        self.listener = FakeListener()
        self.held_at = held_at
        self.made = made
        self.pane = pane
        self.ran_pane = ran
        self.armed = armed
        self.unended = unended
        # Each PATH the start found its tmux on.
        self.found_on: list[str] = []
        self.reached = asyncio.Event()
        self.released = asyncio.Event()
        self.made_on: list[tuple[Clock, Callable[[WideEvent], None]]] = []
        self.started_on: dict[str, ClaudeCode] = {}
        self.did: list[str] = []
        self.told: set[str] = set()

    @property
    def terminal(self) -> dict[str, str]:
        """The environment of a terminal outside any session, as the station inherited it."""
        return as_from_a_terminal(self.inherited)

    @property
    def socket(self) -> Path:
        """The socket of the server tmux picks in `terminal`."""
        return reached(self.terminal, USER)

    @property
    def station(self) -> Station:
        return Station(
            self.config_dir,
            workdir(self.config_dir),
            "claude-sonnet-5-5",
            ThroughProxy("127.0.0.1:1", "the-runs-credential", self.config_dir / "trusted.pem"),
            self.inherited,
        )

    def started(self, clock: Clock, record: Record) -> asyncio.Future[BrainUp]:
        launch = Launch(
            self.station,
            Account("claude.ai", "brain@example.com"),
            "You are hands.",
            '{"mcpServers": {}}',
            Fresh(SESSION, None),
            Runnable(PinnedClaude(self.config_dir / "claude", pinned.PIN.version), None),
        )
        return asyncio.ensure_future(
            start(
                launch,
                BrainSession(SESSION),
                clock,
                record,
                children_on=self._children_on,
                pseudoterminals_on=self._pseudoterminals_on,
                terminals_on=self._terminals_on,
                processes=self.processes,
                listen=self._listen,
            )
        )

    @property
    def workspace(self) -> Path:
        """The workspace the start gave its pane, which its lifeline's script is written in."""
        return Path(self.terminals.asked[0].argv[1]).parent

    def left(self) -> list[str]:
        """What the start left of all it took, each named: none, once it let go of all of it. Its session is ended once
        before its lifeline is started, an earlier hands' left, and once after tmux was asked to make it."""
        listened = bool(self.listener.postings)
        kept = {
            "its listener": listened and not self.listener.let_go,
            "the posting its listener waits on": listened and not self.listener.postings[0].cancelled(),
            "its socket dir": any(self.temporary.glob("hands-brain-*")),
            **{name: not started.exit.done() for name, started in self.started_on.items()},
            "its tmux session": any(
                pane.session == brain_session(self.config_dir)
                for server in self.tmux.servers.values()
                for pane in server.panes
            ),
            "its pane's process": PANE in self.processes.running,
        }
        return [name for name, left in kept.items() if left]

    async def in_tmux(self, clock: Clock) -> InTmux:
        """The brain's fritter in its tmux session, as the start runs it, on these parties: the brain's own start
        (`started`) on them waits for a fritter none of them runs. Within the launch's event, as the start runs it."""
        with unit("brain.launch", lambda _entry: None, begun(clock)):
            return await in_tmux(
                clock,
                self._pseudoterminals_on(clock, lambda _event: None),
                self.processes,
                self.tmux,
                as_from_a_terminal(self.station.inherited),
                self.station,
                Account("claude.ai", "brain@example.com"),
                ["fritter"],
                # Not one the start makes: the start's own, which it lets go of, is the one `left` looks for.
                Path(tempfile.mkdtemp(prefix="workspace-")),
            )

    async def at(self, step: Step) -> None:
        if step == self.held_at:
            self.reached.set()
            await self.released.wait()

    def _children_on(self, clock: Clock, emit: Callable[[WideEvent], None]) -> fakechildren.FakeChildren:
        self.made_on.append((clock, emit))
        return self.programs(clock, emit)

    def _pseudoterminals_on(self, clock: Clock, emit: Callable[[WideEvent], None]) -> "_Terminals":
        self.made_on.append((clock, emit))
        return _Terminals(self)

    async def _listen(self, posting: asyncio.Future[Posting]) -> HookListener:
        await self.at("listening")
        return await self.listener.listen(posting)

    def _terminals_on(self, _children: Children, path: str) -> "_Tmux":
        self.found_on.append(path)
        return self.tmux


class _Tmux(FakeTerminals):
    """The user's tmux servers on fake terminals, as its parties say they answer the start: what the start asked of them
    kept in their `did`, and each held at its step."""

    def __init__(self, parties: _Parties) -> None:
        super().__init__(opened=self._ran, closed=self._hung_up)
        self._parties = parties
        # What the brain's session was made with: its name, folder, command, environment and size.
        self.made: tuple[str, Path, tuple[str, ...], Mapping[str, str], int, int] | None = None

    @override
    async def end(self, session: str, environment: Mapping[str, str]) -> SessionEnd | Unended:
        parties = self._parties
        if "asked tmux for the session" not in parties.did:
            parties.did.append("ended a session left")
            await parties.at("ending a session left")
            return await super().end(session, environment)
        parties.did.append("ended the session")
        if parties.unended is not None:
            return Unended(parties.unended)
        parties.told = {
            name
            for name in (pane.STOPPING, pane.Told.CLAIMED)
            if (parties.workspace / name).exists(follow_symlinks=False)
        }
        ended = await super().end(session, environment)
        await parties.at("ending the session")
        return ended

    @override
    async def make(
        self,
        session: str,
        folder: Path,
        command: Sequence[str],
        environment: Mapping[str, str],
        columns: int,
        rows: int,
    ) -> Opened | Unkept | Unopened | Unanswered:
        parties = self._parties
        parties.did.append("asked tmux for the session")
        self.made = (session, folder, tuple(command), environment, columns, rows)
        match parties.made:
            case Unopened() | Unanswered() as answer:
                made = answer
            case "kept" | "exits unattached" as kept:
                self.servers.setdefault(parties.socket, FakeServer()).exits_unattached = kept == "exits unattached"
                made = await super().make(session, folder, command, environment, columns, rows)
        if parties.ran_pane:
            assert pane.claim(parties.workspace, pane.Taker.PANE)
        await parties.at("making the session")
        return made

    def _ran(self, made: FakePane, _command: Sequence[str], _environment: Mapping[str, str]) -> None:
        made.pid = PANE
        if self._parties.pane is not None:
            self._parties.processes.add(self._parties.pane)

    def _hung_up(self, ended: FakePane) -> None:
        # Its end hangs up the pane's process, as the kernel hangs up the controlling process of a terminal closed: no
        # signal of hands', so none a refusal of hands' signals stops.
        processes = self._parties.processes
        if (
            ended.pid == PANE
            and (hung_up := processes.running.get(PANE)) is not None
            and signal.SIGHUP not in hung_up.caught
        ):
            processes.end(PANE)


class _Terminals:
    """The lifeline, on FakePseudoterminals: kept in its parties' `started_on` by its name, and its start and stop in
    their `did`."""

    def __init__(self, parties: _Parties) -> None:
        self._parties = parties

    async def start(self, argv: Sequence[str], cwd: Path, environment: Mapping[str, str]) -> ClaudeCode | NeverStarted:
        assert argv[0] == "/bin/sh", argv
        await self._parties.at("starting the lifeline")
        started = await self._parties.terminals.start(argv, cwd, environment)
        if isinstance(started, NeverStarted):
            return started
        if self._parties.armed:
            # As its script says it once its trap is set.
            with (Path(argv[1]).parent / lifeline.ARMED).open("a") as armed:
                _ = armed.write("armed\n")
        self._parties.did.append("started the lifeline")
        self._parties.started_on["the lifeline"] = started
        return _Watched(started, "the lifeline", self._parties.did)


class _Watched:
    """A terminal the start runs, its stop kept in `did`."""

    def __init__(self, started: ClaudeCode, name: str, did: list[str]) -> None:
        self._started = started
        self._name = name
        self._did = did

    @property
    def pid(self) -> int:
        return self._started.pid

    @property
    def exit(self) -> "asyncio.Future[Ending | Lost]":
        return self._started.exit

    async def stop(self) -> Ending | Lost | Unreaped:
        self._did.append(f"stopped {self._name}")
        return await self._started.stop()


def _launched(recorded: list[Entry]) -> WideEvent:
    [launched] = [entry for entry in recorded if isinstance(entry, WideEvent) and entry.event == "brain.launch"]
    return launched


async def test_a_start_whose_pane_is_gone_as_tmux_says_it_made_it_is_refused_with_how_it_ended_lets_go_of_all_it_took_and_forgets_its_conversation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = VirtualClock()
    # The pane's process ended before tmux's answer reached hands, never having taken the claim.
    parties = _Parties(tmp_path, monkeypatch, pane=None)
    recorded: list[Entry] = []
    starting = parties.started(clock, recorded.append)
    # Said by how its pane ended and what the start waited for, never by what a terminal drew: an end heard as it came,
    # after the start's first look for the brain.
    with pytest.raises(
        Unstartable,
        match=r"^the brain's pane never ran while fritter had not started the brain and opened its socket, 0\.0s into its start$",
    ):
        await starting
    # Both its parties made on the one clock and record it was started on.
    assert parties.made_on == [(clock, recorded.append), (clock, recorded.append)]
    assert parties.did == [
        "ended a session left",
        "started the lifeline",
        "asked tmux for the session",
        "ended the session",
        "stopped the lifeline",
    ]
    assert (parties.found_on, parties.left(), held(parties.config_dir).exists()) == ([PATH], [], False)
    launched = _launched(recorded)
    assert (launched.outcome, launched.facts["tmux_session"], launched.facts["ending"], launched.facts["let_go"]) == (
        "failed",
        brain_session(parties.config_dir),
        "never_ran",
        HELD,
    )


async def test_a_pane_whose_process_ends_while_the_brain_starts_fails_the_start_as_it_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = VirtualClock()
    parties = _Parties(tmp_path, monkeypatch)
    starting = parties.started(clock, lambda _entry: None)
    await clock.sleeping(0.05)
    # Watched from tmux's answer: an end before the pane's process took the claim, as one that fails as it starts, is
    # heard as it comes.
    parties.processes.end(PANE)
    with pytest.raises(
        Unstartable,
        match=r"^the brain's pane never ran while fritter had not started the brain and opened its socket, 0\.0s into its start$",
    ):
        await starting
    assert parties.left() == []


async def test_a_start_makes_the_brains_session_as_from_a_terminal_once_its_lifeline_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = VirtualClock()
    parties = _Parties(tmp_path, monkeypatch)
    starting = parties.started(clock, lambda _entry: None)
    await clock.sleeping(0.05)
    # [LAW:no-ambient-temporal-coupling] what ends the session at hands' end runs before tmux is asked for the session,
    # so no session is ever made that nothing of hands' would end.
    assert parties.did == ["ended a session left", "started the lifeline", "asked tmux for the session"]
    [lifeline] = parties.terminals.asked
    workspace = parties.workspace
    # The lifeline ends the session as the start's own end of it does, in the same environment.
    assert lifeline.argv == ("/bin/sh", str(workspace / "lifeline.sh"))
    assert parties.terminal.items() <= lifeline.environment.items()
    ending = parties.tmux.ending(brain_session(parties.config_dir))
    assert isinstance(ending, tuple), ending
    assert shlex.join(ending) in (workspace / "lifeline.sh").read_text()
    # As from a terminal outside any session, so on the server every session hands opens is on, and a server it starts
    # gives the user's windows nothing of hands' own; in the brain's size.
    assert parties.tmux.made is not None
    session, folder, launched, environment, columns, rows = parties.tmux.made
    assert (session, folder, environment, columns, rows) == (
        brain_session(parties.config_dir),
        parties.station.cwd,
        parties.terminal,
        COLS,
        ROWS,
    )
    assert "HF_TOKEN" not in environment
    # Its pane runs the pane's process on the workspace, in hands' own Python, isolated, by a shell that puts its stderr on
    # the workspace's ERR before that Python starts.
    assert launched == (
        "/bin/sh",
        "-c",
        'exec 2>>"$1" && shift && exec "$@"',
        "sh",
        str(workspace / pane.ERR),
        sys.executable,
        "-I",
        str(PANE_PROCESS),
        str(workspace),
    )
    _ = starting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await starting


async def test_a_session_tmux_refuses_fails_the_start_in_tmuxs_words_and_ends_all_it_made_its_lifeline_last(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    refused = Unopened("create window failed: fork failed: Resource temporarily unavailable")
    parties = _Parties(tmp_path, monkeypatch, made=refused, pane=None)
    recorded: list[Entry] = []
    with pytest.raises(
        Unstartable,
        match=r"^tmux did not make the brain's session: create window failed: fork failed: Resource temporarily unavailable$",
    ):
        await parties.started(VirtualClock(), recorded.append)
    # Its session ended once hands had said it stops it and taken the claim, so a pane tmux makes after never runs.
    assert parties.did[2:] == ["asked tmux for the session", "ended the session", "stopped the lifeline"]
    assert (parties.told, parties.left()) == ({pane.STOPPING, pane.Told.CLAIMED}, [])
    assert _launched(recorded).outcome == "failed"


async def test_a_failed_start_whose_session_tmux_did_not_end_says_so_on_its_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parties = _Parties(
        tmp_path,
        monkeypatch,
        made=Unanswered("tmux did not answer new-session: timed out"),
        pane=None,
        unended="server exited unexpectedly",
    )
    recorded: list[Entry] = []
    with pytest.raises(Unstartable, match=r"^the brain's tmux server did not say what it made"):
        await parties.started(VirtualClock(), recorded.append)
    launched = _launched(recorded)
    assert (launched.outcome, launched.facts["session_unended"]) == ("failed", "server exited unexpectedly")


async def test_an_answer_tmux_never_gives_fails_the_start_saying_it_and_ends_the_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parties = _Parties(tmp_path, monkeypatch, made=Unanswered("tmux did not answer new-session: tmux was killed"))
    with pytest.raises(
        Unstartable,
        match=r"^the brain's tmux server did not say what it made of the brain's session: tmux did not answer new-session: tmux was killed$",
    ):
        await parties.started(VirtualClock(), lambda _entry: None)
    assert (parties.did[-2:], parties.told, parties.left()) == (
        ["ended the session", "stopped the lifeline"],
        {pane.STOPPING, pane.Told.CLAIMED},
        [],
    )


async def test_a_pane_hands_cannot_watch_fails_the_start_in_the_kernels_words_and_ends_the_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parties = _Parties(tmp_path, monkeypatch, pane=Running(PANE, refused={WATCH: errno.EMFILE}))
    with pytest.raises(
        Unstartable, match=r"^hands could not watch the brain's pane's process: \[Errno 24\] Too many open files$"
    ):
        await parties.started(VirtualClock(), lambda _entry: None)
    assert (parties.did[-2:], parties.told, parties.left()) == (
        ["ended the session", "stopped the lifeline"],
        {pane.STOPPING, pane.Told.CLAIMED},
        [],
    )


async def test_a_tmux_server_that_exits_once_no_client_is_attached_fails_the_start_and_stops_the_brain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = VirtualClock()
    parties = _Parties(tmp_path, monkeypatch, made="exits unattached")
    recorded: list[Entry] = []
    with pytest.raises(
        Unstartable,
        match=r"^the brain's tmux session would not be kept with no client attached: its server exits once no client is attached to it \(exit-unattached on\)$",
    ):
        await parties.started(clock, recorded.append)
    # Stopped as any running brain is, its pane gone at the session's hangup having never taken the claim: nothing is
    # waited out, and nothing is killed.
    assert (clock.now(), parties.did[-2:], parties.processes.signalled, parties.left()) == (
        0.0,
        ["ended the session", "stopped the lifeline"],
        [],
        [],
    )
    assert _launched(recorded).facts["ending"] == "never_ran"


async def test_a_pane_that_outlives_its_hangup_is_killed_with_its_group_once_its_grace_runs_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = VirtualClock()
    parties = _Parties(tmp_path, monkeypatch, pane=Running(PANE, caught=frozenset({signal.SIGHUP})), ran=True)
    recorded: list[Entry] = []
    starting = parties.started(clock, recorded.append)
    await clock.sleeping(0.05)
    _ = starting.cancel()
    # The pane took the claim, so its end is waited for, within STOP_SECONDS, and its lifeline runs until then.
    await clock.scheduled(STOP_SECONDS)
    assert (parties.did[-1], parties.told, parties.processes.signalled) == (
        "ended the session",
        {pane.STOPPING, pane.Told.CLAIMED},
        [],
    )
    clock.advance(STOP_SECONDS)
    with pytest.raises(asyncio.CancelledError):
        await starting
    assert (parties.processes.signalled, parties.did[-1], parties.left()) == (
        [(Group(PANE), signal.SIGKILL)],
        "stopped the lifeline",
        [],
    )
    assert _launched(recorded).facts["ending"] == "killed"


async def test_a_pane_hands_cannot_kill_once_its_grace_runs_out_is_let_go_of_its_stop_saying_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = VirtualClock()
    parties = _Parties(
        tmp_path,
        monkeypatch,
        pane=Running(PANE, caught=frozenset({signal.SIGHUP}), refused={KILL: errno.EPERM}),
        ran=True,
    )
    recorded: list[Entry] = []
    starting = parties.started(clock, recorded.append)
    await clock.sleeping(0.05)
    _ = starting.cancel()
    await clock.scheduled(STOP_SECONDS)
    clock.advance(STOP_SECONDS)
    with pytest.raises(asyncio.CancelledError):
        await starting
    # hands lets go of it, the rest of the start let go of all the same, and says why its pane is left running.
    assert (parties.did[-1], parties.left()) == ("stopped the lifeline", ["its pane's process"])
    launched = _launched(recorded)
    assert (launched.facts["ending"], launched.facts["unkilled"]) == (
        "unkilled",
        f"its group ({PANE}) could not be killed: [Errno 1] Operation not permitted",
    )


async def test_a_lifeline_that_ends_while_the_brain_runs_is_said_as_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, errors: list[str]
) -> None:
    clock = VirtualClock()
    parties = _Parties(tmp_path, monkeypatch, lifeline=Exits(lambda _asked: 137))
    recorded: list[Entry] = []
    starting = parties.started(clock, recorded.append)
    await clock.sleeping(0.05)
    assert taken(errors) == [
        "the lifeline of the brain's session exited 137: hands' end, a crash among them, no longer ends the brain's session"
    ]
    _ = starting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await starting
    # And said on the event of what stopped the brain.
    assert (parties.left(), _launched(recorded).facts["lifeline_lost"]) == ([], "exited 137")


@pytest.mark.parametrize(
    "step",
    ["listening", "ending a session left", "starting the lifeline", "making the session", "waiting for the brain"],
)
async def test_a_start_cancelled_wherever_it_waits_before_its_brain_exists_leaves_nothing_it_took_and_keeps_its_conversation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: Step
) -> None:
    clock = VirtualClock()
    parties = _Parties(tmp_path, monkeypatch, held_at=step)
    starting = parties.started(clock, lambda _entry: None)
    if step == "waiting for the brain":
        await clock.sleeping(0.05)
    else:
        reached = asyncio.ensure_future(parties.reached.wait())
        await asyncio.wait({starting, reached}, return_when=asyncio.FIRST_COMPLETED)
        assert reached.done(), starting
    _ = starting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await starting
    # A start only cancelled keeps the conversation it would have resumed, for the next.
    assert (parties.left(), held(parties.config_dir).read_text().strip()) == ([], HELD)
    if "asked tmux for the session" in parties.did:
        # A session tmux makes after its stop, from the request held, finds the claim taken and never starts fritter.
        assert parties.told == {pane.STOPPING, pane.Told.CLAIMED}


# When a process that took the pane's pid started: a minute after the pane's own process.
TAKEN_AT = PANE_RUNS.start + 60


async def test_a_pane_that_exits_while_tmux_ends_its_session_never_ran_fritter_once_hands_has_taken_its_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = VirtualClock()
    parties = _Parties(tmp_path, monkeypatch, held_at="ending the session")
    running = await parties.in_tmux(clock)
    stopping = asyncio.ensure_future(running.stop())
    await parties.reached.wait()
    # The pane's process has exited at the session's end, and tmux has not yet said it ended the session.
    ending = await running.exit
    parties.released.set()
    await stopping
    assert (ending, parties.told, parties.left()) == (NeverRan(), {pane.STOPPING, pane.Told.CLAIMED}, [])


async def test_a_brain_stopped_twice_is_stopped_once_and_let_go_of_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = VirtualClock()
    parties = _Parties(
        tmp_path, monkeypatch, pane=Running(PANE, caught=frozenset({signal.SIGHUP}), refused={KILL: errno.EPERM})
    )
    running = await parties.in_tmux(clock)
    stops = asyncio.gather(running.stop(), running.stop())
    await clock.scheduled(STOP_SECONDS)
    clock.advance(STOP_SECONDS)
    _ = await stops
    assert (
        parties.did.count("ended the session"),
        parties.did.count("stopped the lifeline"),
        running.exit.result(),
    ) == (
        1,
        1,
        Unkilled(f"its group ({PANE}) could not be killed: [Errno 1] Operation not permitted"),
    )


async def test_a_pane_whose_start_the_kernel_will_not_say_fails_the_start_and_ends_the_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parties = _Parties(tmp_path, monkeypatch, pane=Running(PANE, refused={PROC_PID: errno.EPERM}))
    with pytest.raises(
        Unstartable,
        match=rf"^when the brain's pane's process \({PANE}\) started could not be read: \[Errno 1\] sysctl could not say when pid {PANE} started: Operation not permitted$",
    ):
        _ = await parties.in_tmux(VirtualClock())
    assert (parties.did[-2:], parties.told) == (
        ["ended the session", "stopped the lifeline"],
        {pane.STOPPING, pane.Told.CLAIMED},
    )


async def test_a_pane_whose_pid_a_later_process_took_as_its_grace_ran_out_is_never_killed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = VirtualClock()
    parties = _Parties(tmp_path, monkeypatch, pane=Running(PANE, caught=frozenset({signal.SIGHUP})))
    running = await parties.in_tmux(clock)
    stopping = asyncio.ensure_future(running.stop())
    await clock.scheduled(STOP_SECONDS)
    # The pane's process exits, and a later process takes its pid, before the loop has read the pane's watch.
    parties.processes.add(Running(PANE, start=TAKEN_AT))
    clock.advance(STOP_SECONDS)
    await settled()
    assert not stopping.done()
    # Its watch read.
    parties.processes.end(PANE)
    await stopping
    assert (parties.processes.signalled, running.exit.result()) == ([], NeverRan())


async def test_a_pane_gone_unheard_as_its_grace_runs_out_has_the_group_it_left_behind_killed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = VirtualClock()
    parties = _Parties(tmp_path, monkeypatch, pane=Running(PANE, caught=frozenset({signal.SIGHUP})))
    running = await parties.in_tmux(clock)
    fritter = Running(PANE + 1, parent=LAUNCHD, leader=PANE)
    parties.processes.add(fritter)
    stopping = asyncio.ensure_future(running.stop())
    await clock.scheduled(STOP_SECONDS)
    # The pane's process exits and is reaped, leaving fritter in its group, before the loop has read the pane's watch.
    parties.processes.gone(PANE)
    clock.advance(STOP_SECONDS)
    await clock.scheduled(STOP_SECONDS + KILL_GRACE_SECONDS)
    # Its watch read.
    parties.processes.heard(PANE)
    assert await stopping == Unfinished()
    assert (parties.processes.signalled, fritter.pid in parties.processes.running, running.exit.result()) == (
        [(Group(PANE), signal.SIGKILL)],
        False,
        KilledByHands(),
    )


async def test_a_pane_the_kernel_will_not_tell_from_a_later_process_as_its_grace_runs_out_is_let_go_of_saying_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = VirtualClock()
    parties = _Parties(tmp_path, monkeypatch, pane=Running(PANE, caught=frozenset({signal.SIGHUP})))
    running = await parties.in_tmux(clock)
    parties.processes.add(Running(PANE, caught=frozenset({signal.SIGHUP}), refused={PROC_PID: errno.EPERM}))
    stopping = asyncio.ensure_future(running.stop())
    await clock.scheduled(STOP_SECONDS)
    clock.advance(STOP_SECONDS)
    await stopping
    assert (parties.processes.signalled, running.exit.result()) == (
        [],
        Unkilled(
            f"whether its pid ({PANE}) is still its own could not be read: [Errno 1] sysctl could not say when pid {PANE} started: Operation not permitted"
        ),
    )


@pytest.mark.parametrize(
    ("written", "said"),
    [
        ("tmux: no server running\n", "its lifeline's stderr: tmux: no server running"),
        ("", "its lifeline wrote nothing to its stderr"),
        (None, "its lifeline left no stderr"),
    ],
)
async def test_a_session_an_earlier_hands_left_is_ended_and_said_as_its_lifelines_failure_in_its_words(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, errors: list[str], written: str | None, said: str
) -> None:
    parties = _Parties(tmp_path, monkeypatch, left=True)
    if written is not None:
        _ = (parties.config_dir / lifeline.ERR).write_text(written)
    running = await parties.in_tmux(VirtualClock())
    assert taken(errors) == [
        f"ended tmux session {brain_session(parties.config_dir)}, a brain an earlier hands left running: {said}"
    ]
    await running.stop()


async def test_a_lifeline_that_never_says_its_trap_is_set_fails_the_start_before_tmux_is_asked_for_the_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = VirtualClock()
    parties = _Parties(tmp_path, monkeypatch, armed=False)
    making = asyncio.ensure_future(parties.in_tmux(clock))
    await clock.sleeping(lifeline.ARM_SECONDS)
    clock.advance(lifeline.ARM_SECONDS)
    with pytest.raises(
        Unstartable, match=r"^the lifeline of the brain's session had not said its trap was set after 5s$"
    ):
        _ = await making
    assert (parties.did, parties.left()) == (
        ["ended a session left", "started the lifeline", "stopped the lifeline"],
        [],
    )


async def test_a_start_with_no_tmux_to_end_its_session_at_hands_end_makes_none_and_says_there_is_no_tmux(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parties = _Parties(tmp_path, monkeypatch)
    clock = VirtualClock()
    with pytest.raises(
        Unstartable,
        match=r"^tmux cannot end the brain's session at hands' end, so none is made: no tmux is on the PATH /nowhere$",
    ):
        _ = await in_tmux(
            clock,
            _Terminals(parties),
            parties.processes,
            NoTmux("no tmux is on the PATH /nowhere"),
            as_from_a_terminal(parties.station.inherited),
            parties.station,
            Account("claude.ai", "brain@example.com"),
            ["fritter"],
            Path(tempfile.mkdtemp(prefix="workspace-")),
        )
    # Nothing asked of tmux, and no lifeline started.
    assert (parties.did, parties.left()) == ([], [])


async def test_a_lifeline_that_ends_before_it_says_its_trap_is_set_fails_the_start_saying_how(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parties = _Parties(tmp_path, monkeypatch, armed=False, lifeline=Exits(lambda _asked: 2))
    with pytest.raises(
        Unstartable, match=r"^the lifeline of the brain's session exited 2 before it said its trap was set$"
    ):
        _ = await parties.in_tmux(VirtualClock())
    assert "asked tmux for the session" not in parties.did


async def test_a_stop_says_the_session_tmux_did_not_end_and_the_lifeline_that_outlived_its_own_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = VirtualClock()
    parties = _Parties(tmp_path, monkeypatch, unended="server exited unexpectedly", lifeline=Outlives())
    running = await parties.in_tmux(clock)
    stopping = asyncio.ensure_future(running.stop())
    await clock.scheduled(STOP_SECONDS)
    clock.advance(STOP_SECONDS)
    assert await stopping == Unfinished(
        unended="server exited unexpectedly",
        unstopped=said(Unreaped((Kill(Stop(STOP_SECONDS)),), parties.started_on["the lifeline"].pid)),
    )


async def test_a_pane_its_kill_does_not_end_within_the_grace_a_kill_has_is_let_go_of_saying_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = VirtualClock()
    # As a process in I/O nothing interrupts lives on past its kill until that I/O returns.
    parties = _Parties(tmp_path, monkeypatch, pane=Running(PANE, caught=frozenset({signal.SIGHUP, signal.SIGKILL})))
    running = await parties.in_tmux(clock)
    stopping = asyncio.ensure_future(running.stop())
    await clock.scheduled(STOP_SECONDS)
    clock.advance(STOP_SECONDS)
    await clock.scheduled(STOP_SECONDS + KILL_GRACE_SECONDS)
    assert not stopping.done()
    clock.advance(KILL_GRACE_SECONDS)
    assert await stopping == Unfinished()
    assert (parties.processes.signalled, running.exit.result(), parties.did[-1], parties.left()) == (
        [(Group(PANE), signal.SIGKILL)],
        Unkilled("its end was not heard within 2s of its grace's end"),
        "stopped the lifeline",
        ["its pane's process"],
    )
