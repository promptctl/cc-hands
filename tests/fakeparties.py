"""`hands` as a test runs it: cli.main on a fake of every party the root binds, each test naming only those its behavior
rests on, on the clock it hands, and the pin and release it names."""

from collections.abc import Mapping, Sequence
from typing import TypedDict, Unpack

from fakechildren import Programs, exited
from fakeindicators import FakeIndicators
from fakelistener import FakeListener
from fakeprocesses import processes
from fakepseudoterminals import FakePseudoterminals
from faketerminals import FakeFritters, FakeTerminals
from fakewatchdogtimer import FakeWatchdogTimer
from fixtures.fakemachine import UNMANAGED

from hands.brain import configdir, pinned
from hands.brain.hooklistener import Listen
from hands.clock import Clock
from hands.daemon import cli
from hands.daemon.indicatorprocess import Indicators
from hands.daemon.watchdog import WatchdogTimer
from hands.sessions.child import Children, ChildrenOn
from hands.sessions.home import Home
from hands.sessions.processes import Processes
from hands.sessions.pseudoterminal import PseudoterminalsOn
from hands.sessions.terminals import InspectPrompt, Terminals, TerminalsOn
from hands.voice import library

# A keychain that holds no Hugging Face token, as `security` says of an item it has none of.
NO_TOKEN = exited(library.NOT_IN_KEYCHAIN)


class Parties(TypedDict, total=False):
    """The parties a test names: the rest are the fakes main_on_fakes gives."""

    processes: Processes
    indicators: Indicators
    machine: configdir.Machine
    children_on: ChildrenOn
    pseudoterminals_on: PseudoterminalsOn
    terminals_on: TerminalsOn
    inspect_prompt: InspectPrompt
    listen: Listen
    watchdog_timer: WatchdogTimer


def no_terminals(_children: Children, _environment: Mapping[str, str]) -> Terminals:
    """The user's tmux servers, holding none."""
    return FakeTerminals()


def main_on_fakes(
    argv: Sequence[str],
    clock: Clock,
    pin: pinned.Pin = pinned.PIN,
    release: pinned.Source = pinned.RELEASE,
    *,
    application: Home | None = None,
    **named: Unpack[Parties],
) -> int:
    """[LAW:locality-or-seam] the one place a test's command meets the root's parties, so a party the root gains is added
    here alone: a table of launchd alone, indicators that start nothing, a Mac with no managed policy, and children that
    stand in for `security` alone, a keychain holding no token, pseudo-terminals that stand in for no program, tmux
    servers holding no session, a listener no hook reaches, and a watchdog timer that never runs out, where the test
    names none of its own."""
    return cli.main(argv, clock, pin, release, application=application, parties=cli.Parties(
        processes=named.get("processes", processes()), indicators=named.get("indicators", FakeIndicators()), machine=named.get("machine", UNMANAGED),
        children_on=named.get("children_on", Programs({"security": NO_TOKEN})), pseudoterminals_on=named.get("pseudoterminals_on", lambda _clock, _emit: FakePseudoterminals()),
        terminals_on=named.get("terminals_on", no_terminals), listen=named.get("listen", FakeListener().listen),
        inspect_prompt=named.get("inspect_prompt", FakeFritters().inspect),
        watchdog_timer=named.get("watchdog_timer", FakeWatchdogTimer()),
    ))  # fmt: skip
