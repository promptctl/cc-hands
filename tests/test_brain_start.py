"""The brain's start (hands.brain.process.start) on fakes: what it asks of the parties it is handed, and what a start that
does not come up lets go of. The start on the real parties is test_brain.py's, `outside`."""

import asyncio
import os
from pathlib import Path

import pytest

from fakechildren import FakeChildren, exited
from fakepseudoterminals import FakePseudoterminals, Shows
from hands.brain import pinned
from hands.brain.configdir import Unstartable
from hands.brain.process import Fresh, HookListener, Launch, Posting, Station, brain_session, start, workdir
from hands.brain.session import BrainSession
from hands.core.session import PinnedClaude, Runnable, SessionId
from hands.core.wire import ThroughProxy
from hands.sessions.audit import Entry
from hands.sessions.wide import WideEvent
from hands.virtualclock import VirtualClock
from hands.voice.backends import Account

SESSION = SessionId("b1")
# What hands' client of the brain's pane showed before it ended.
SHOWN = "tmux: the brain's session could not be made"


class _Parties:
    """The parties a start is handed, each a fake that keeps what it was asked: tmux on the PATH, which finds no server
    of an earlier hands' to end a session on; hands' client of the pane, which shows SHOWN and exits `client`, or runs
    until it is stopped; and a listener, kept with the posting it was handed and whether it was let go of."""

    def __init__(self, tmp: Path, clock: VirtualClock, client: int | None) -> None:
        self.tmux = tmp / "bin" / "tmux"
        self.tmux.parent.mkdir()
        self.tmux.touch(mode=0o755)
        self.socket = tmp / "tmux" / f"tmux-{os.getuid()}" / "default"
        self.children = FakeChildren(clock, {str(self.tmux): exited(1, err=f"no server running on {self.socket}\n".encode())})
        self.pseudoterminals = FakePseudoterminals({"/bin/sh": Shows(lambda _asked: SHOWN, client)})
        self.postings: list[asyncio.Future[Posting]] = []
        self.closed = False

    async def listen(self, posting: asyncio.Future[Posting]) -> HookListener:
        self.postings.append(posting)
        return HookListener("http://127.0.0.1:9", self._close)

    async def _close(self) -> None:
        self.closed = True

    def launch(self, tmp: Path) -> Launch:
        station = Station(tmp / "brain", workdir(tmp / "brain"), "claude-sonnet-5-5", ThroughProxy("127.0.0.1:1", "the-runs-credential", tmp / "trusted.pem"), {"PATH": str(self.tmux.parent), "TMUX_TMPDIR": str(tmp / "tmux")})
        return Launch(station, Account("claude.ai", "brain@example.com"), "You are hands.", '{"mcpServers": {}}', Fresh(SESSION, None), Runnable(PinnedClaude(tmp / "claude", pinned.PIN.version), None))

    def ended_twice(self, tmp: Path) -> bool:
        """Whether tmux was run through the children the start was handed to end the brain's session twice: one an
        earlier hands left, before the brain's is made, and the brain's own, as the start lets go of its pane."""
        ended = (str(self.tmux), "-S", str(self.socket), "kill-session", "-t", f"={brain_session(tmp / 'brain')}")
        return [asked.argv for asked in self.children.asked] == [ended, ended]

    def let_go(self) -> tuple[bool, bool, bool]:
        """Whether the start let go of all it took: its listener, the posting it would have answered hooks with, and
        the directory its pane worked in, which hands' client was started from."""
        [client] = self.pseudoterminals.asked
        return self.closed, self.postings[0].cancelled(), Path(client.argv[1]).parent.exists()


async def test_a_start_whose_pane_ends_before_its_brain_comes_up_is_refused_with_what_it_showed_and_lets_go_of_all_it_took(tmp_path: Path) -> None:
    clock = VirtualClock()
    parties = _Parties(tmp_path, clock, 1)
    recorded: list[Entry] = []
    starting = asyncio.ensure_future(start(parties.launch(tmp_path), BrainSession(SESSION), record=recorded.append, children=parties.children, pseudoterminals_on=lambda _clock, _emit: parties.pseudoterminals, listen=parties.listen))
    # The launch looks for its brain until it sees the pane's end.
    await clock.sleeping(0.05)
    clock.advance_to(0.05)
    with pytest.raises(Unstartable, match=f"the brain's tmux session was ended under it while fritter had not started the brain and opened its socket; it showed:\n{SHOWN}"):
        await starting
    assert (parties.ended_twice(tmp_path), parties.let_go()) == (True, (True, True, False))
    [launched] = [entry for entry in recorded if isinstance(entry, WideEvent) and entry.event == "brain.launch"]
    assert (launched.outcome, launched.facts["tmux_session"]) == ("failed", brain_session(tmp_path / "brain"))


async def test_a_start_cancelled_while_it_waits_for_its_brain_stops_its_pane_and_lets_go_of_all_it_took(tmp_path: Path) -> None:
    clock = VirtualClock()
    parties = _Parties(tmp_path, clock, None)
    starting = asyncio.ensure_future(start(parties.launch(tmp_path), BrainSession(SESSION), record=lambda _entry: None, children=parties.children, pseudoterminals_on=lambda _clock, _emit: parties.pseudoterminals, listen=parties.listen))
    await clock.sleeping(0.05)
    starting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await starting
    assert (parties.ended_twice(tmp_path), parties.let_go()) == (True, (True, True, False))
