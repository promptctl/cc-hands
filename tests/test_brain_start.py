"""The brain's start (hands.brain.process.start) on fakes: what it makes its parties on, what it asks of them, and what a
start that does not come up lets go of, wherever it was. The start on the real parties is test_brain.py's, `outside`."""

import asyncio
import errno
import os
import signal
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Literal

import fakechildren
import pytest
from conftest import settled, taken
from fakechildren import Answer, Answers, Programs, exited
from fakelistener import FakeListener
from fakeprocesses import KILL, LAUNCHD, PROC_PID, WATCH, Group, Running, processes
from fakepseudoterminals import Exits, FakePseudoterminals, Hangs, Outlives, Runs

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
from hands.core.wire import ThroughProxy
from hands.sessions.audit import Entry, Record
from hands.sessions.child import KILL_GRACE_SECONDS, Ending, Kill, Lost, NeverStarted, Stop, Unreaped, said
from hands.sessions.pseudoterminal import STOP_SECONDS, ClaudeCode
from hands.sessions.tmux import OPEN_SECONDS, PRINTED
from hands.sessions.wide import WideEvent
from hands.virtualclock import VirtualClock
from hands.voice.backends import Account

# [LAW:no-silent-failure] an error the start logs fails the test that did not take it.
pytestmark = pytest.mark.usefixtures("errors")

SESSION = SessionId("b1")
# The conversation an earlier start left held, which this one resumes.
HELD = SessionId("a0")
# The pid of the pane's process tmux makes, and what tmux answers the command list that makes the brain's session: that
# pane, as `-P` prints it, and the server's exit-unattached, read last.
PANE = 4242
MADE = exited(0, out=f"/private/tmp/tmux-501/default %7 {PANE}\noff\n".encode())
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
    their makers, kept in `made_on`: tmux on the PATH, which finds no server of an earlier hands' to end a session on,
    or ends the session one left where `left`, and answers the making of the brain's session `made`, having made the
    pane's process `pane` (none where None, as one already gone as tmux answers), which the session's end hangs up, or
    refuses that end with `unended`, where it is given; the lifeline, which runs as `lifeline` says, and says its trap is
    set as it starts where `armed`; the processes; and a listener. Where `ran`, the pane takes the workspace's claim as
    tmux makes its session, as a pane that ran does. What the start did is kept in `did`, oldest first, and which of
    hands' words to the pane the workspace held as the session was ended in `told`. The party at `held_at` holds the
    start once it reaches it, and says so in `reached`, until the test sets `released`."""

    def __init__(
        self,
        tmp: Path,
        monkeypatch: pytest.MonkeyPatch,
        held_at: Step | None = None,
        made: Answer = MADE,
        pane: Running | None = PANE_RUNS,
        lifeline: Runs = HANGS,
        ran: bool = False,
        armed: bool = True,
        left: bool = False,
        unended: bytes | None = None,
    ) -> None:
        self.config_dir = tmp / "brain"
        self.config_dir.mkdir()
        hold(self.config_dir, HELD)
        self.tmux = tmp / "bin" / "tmux"
        self.tmux.parent.mkdir()
        self.tmux.touch(mode=0o755)
        self.socket = tmp / "tmux" / f"tmux-{os.getuid()}" / "default"
        self.inherited = {"PATH": str(self.tmux.parent), "TMUX_TMPDIR": str(self.socket.parent.parent)}
        # The start's socket dir is made in the test's own temporary directory, where the test can see it go.
        self.temporary = tmp / "tmp"
        self.temporary.mkdir()
        monkeypatch.setattr(tempfile, "tempdir", str(self.temporary))
        self.programs = Programs({str(self.tmux): Answers(self._tmux)})
        self.terminals = FakePseudoterminals({"/bin/sh": lifeline})
        self.processes = processes()
        self.listener = FakeListener()
        self.held_at = held_at
        self.made = made
        self.pane = pane
        self.ran_pane = ran
        self.armed = armed
        self.left_running = left
        self.unended = unended
        self.reached = asyncio.Event()
        self.released = asyncio.Event()
        self.made_on: list[tuple[Clock, Callable[[WideEvent], None]]] = []
        self.started_on: dict[str, ClaudeCode] = {}
        self.did: list[str] = []
        self.told: set[str] = set()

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
                processes=self.processes,
                listen=self._listen,
            )
        )

    @property
    def workspace(self) -> Path:
        """The workspace the start gave its pane, which its lifeline's script is written in."""
        return Path(self.terminals.asked[0].argv[1]).parent

    def ran(self) -> list[tuple[str, ...]]:
        """What tmux was run with, through the children the start made, oldest first."""
        return [asked.argv for asked in self.programs.asked]

    def ended(self) -> tuple[str, ...]:
        """How tmux is run to end the brain's session."""
        return (str(self.tmux), "-S", str(self.socket), "kill-session", "-t", f"={brain_session(self.config_dir)}")

    def left(self) -> list[str]:
        """What the start left of all it took, each named: none, once it let go of all of it. Its session is ended once
        before its lifeline is started, an earlier hands' left, and once after tmux was asked to make it."""
        listened = bool(self.listener.postings)
        asked = "asked tmux for the session" in self.did
        kept = {
            "its listener": listened and not self.listener.let_go,
            "the posting its listener waits on": listened and not self.listener.postings[0].cancelled(),
            "its socket dir": any(self.temporary.glob("hands-brain-*")),
            **{name: not started.exit.done() for name, started in self.started_on.items()},
            "its tmux session": asked
            and "ended the session" not in self.did[self.did.index("asked tmux for the session") :],
            "its pane's process": PANE in self.processes.running,
        }
        return [name for name, left in kept.items() if left]

    async def in_tmux(self, clock: Clock) -> InTmux:
        """The brain's fritter in its tmux session, as the start runs it, on these parties: the brain's own start
        (`started`) on them waits for a fritter none of them runs."""
        return await in_tmux(
            self._children_on(clock, lambda _event: None),
            self._pseudoterminals_on(clock, lambda _event: None),
            self.processes,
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

    async def _tmux(self, asked: fakechildren.Asked) -> Answer:
        match asked.argv[3]:
            case "kill-session" if "asked tmux for the session" not in self.did:
                self.did.append("ended a session left")
                await self.at("ending a session left")
                return (
                    exited(0) if self.left_running else exited(1, err=f"no server running on {self.socket}\n".encode())
                )
            case "kill-session" if self.unended is not None:
                self.did.append("ended the session")
                return exited(1, err=self.unended)
            case "kill-session":
                self.did.append("ended the session")
                self.told = {
                    name
                    for name in (pane.STOPPING, pane.Told.CLAIMED)
                    if (self.workspace / name).exists(follow_symlinks=False)
                }
                # Its end hangs up the pane's process, as the kernel hangs up the controlling process of a terminal
                # closed: no signal of hands', so none a refusal of hands' signals stops.
                if (hung_up := self.processes.running.get(PANE)) is not None and signal.SIGHUP not in hung_up.caught:
                    self.processes.end(PANE)
                await self.at("ending the session")
                return exited(0)
            case _:
                self.did.append("asked tmux for the session")
                if self.pane is not None:
                    self.processes.add(self.pane)
                if self.ran_pane:
                    assert pane.claim(self.workspace, pane.Taker.PANE)
                await self.at("making the session")
                return self.made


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
    assert (
        [argv for argv in parties.ran() if argv[3] == "kill-session"],
        parties.left(),
        held(parties.config_dir).exists(),
    ) == ([parties.ended(), parties.ended()], [], False)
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


async def test_a_start_makes_the_brains_session_in_hands_own_environment_once_its_lifeline_runs(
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
    assert lifeline.argv == ("/bin/sh", str(workspace / "lifeline.sh"))
    made = parties.programs.asked[1]
    # In hands' own environment, as a server it starts gives every window it, within the time an open of a session has;
    # tmux saying, as it makes it, which pane it made.
    assert (made.argv[:8], made.env, made.limit) == (
        (str(parties.tmux), "-S", str(parties.socket), "new-session", "-d", "-P", "-F", PRINTED),
        parties.inherited,
        OPEN_SECONDS,
    )
    # Its pane runs the pane's process on the workspace, in hands' own Python, isolated, by a shell that puts its stderr on
    # the workspace's ERR before that Python starts.
    at = made.argv.index("/bin/sh")
    assert made.argv[at : at + 9] == (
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
    refused = exited(1, err=b"create window failed: fork failed: Resource temporarily unavailable\n")
    parties = _Parties(tmp_path, monkeypatch, made=refused, pane=None)
    recorded: list[Entry] = []
    with pytest.raises(
        Unstartable,
        match=r"^tmux refused the commands that make the brain's session: create window failed: fork failed: Resource temporarily unavailable$",
    ):
        await parties.started(VirtualClock(), recorded.append)
    # Its session ended once hands had said it stops it and taken the claim, so a pane tmux makes after never runs.
    assert parties.did[2:] == ["asked tmux for the session", "ended the session", "stopped the lifeline"]
    assert (parties.told, parties.left()) == ({pane.STOPPING, pane.Told.CLAIMED}, [])
    assert _launched(recorded).outcome == "failed"


async def test_an_answer_tmux_never_gives_fails_the_start_saying_it_and_ends_the_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parties = _Parties(tmp_path, monkeypatch, made=exited(0, out=b"off\n"))
    with pytest.raises(Unstartable, match=r"^tmux made the brain's session with an answer hands cannot read: 'off'$"):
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


@pytest.mark.parametrize(
    ("unattached", "refused"),
    [
        (
            b"on\n",
            r"^the user's tmux server exits once no client is attached to it \(exit-unattached on\), and the brain runs with none attached$",
        ),
        (b"maybe\n", r"^tmux made the brain's session with an answer hands cannot read: '.* %7 4242\\nmaybe'$"),
    ],
)
async def test_a_tmux_server_that_exits_once_no_client_is_attached_or_says_it_unreadably_fails_the_start_and_stops_the_brain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unattached: bytes, refused: str
) -> None:
    clock = VirtualClock()
    parties = _Parties(
        tmp_path, monkeypatch, made=exited(0, out=f"/private/tmp/tmux-501/default %7 {PANE}\n".encode() + unattached)
    )
    recorded: list[Entry] = []
    with pytest.raises(Unstartable, match=refused):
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
    await clock.sleeping(OPEN_SECONDS)
    clock.advance(OPEN_SECONDS)
    with pytest.raises(
        Unstartable, match=r"^the lifeline of the brain's session had not said its trap was set after 5s$"
    ):
        _ = await making
    assert (parties.did, parties.left()) == (
        ["ended a session left", "started the lifeline", "stopped the lifeline"],
        [],
    )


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
    parties = _Parties(tmp_path, monkeypatch, unended=b"server exited unexpectedly\n", lifeline=Outlives())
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
