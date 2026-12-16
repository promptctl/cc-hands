"""Private Claude installation and account check for Hands.app."""

import asyncio
from collections.abc import Callable, Coroutine, Mapping
from dataclasses import dataclass
from pathlib import Path

from hands.brain import configdir, pinned
from hands.brain.check import Result, check
from hands.clock import Clock
from hands.daemon import cli
from hands.sessions import wide
from hands.sessions.child import Children
from hands.sessions.home import Home
from hands.voice.backends import Account

type Prove = Callable[[Path, Account, str], Result]


@dataclass(frozen=True)
class Setup:
    home: Home
    environment: Mapping[str, str]
    parties: cli.Parties
    clock: Clock
    record: Callable[[wide.WideEvent], None]
    release: pinned.Pin
    source: pinned.Source
    prove: Prove

    @property
    def children(self) -> Children:
        # The guide records outcomes only. Neither login output nor the proxy credential belongs in a child event.
        return self.parties.children_on(self.clock, lambda _: None)

    def private_home(self) -> None:
        brain = self.home.brain
        target = self.release.claude(brain)
        paths = (
            brain,
            target.parent.parent,
            target.parent,
            target,
            configdir.cwd(brain),
            brain / configdir.SETTINGS,
            brain / ".claude.json",
            brain / "billing",
            self.home.trust,
        )
        if not self.home.application_marker.is_file() or any(path.is_symlink() for path in paths):
            raise OSError("Hands needs its own local data folder")


def setup(
    home: Home,
    environment: Mapping[str, str],
    parties: cli.Parties,
    clock: Clock,
    record: Callable[[wide.WideEvent], None],
) -> Setup:
    def prove(path: Path, account: Account, model: str) -> Result:
        terminals = parties.pseudoterminals_on(clock, lambda _: None)
        question: Coroutine[object, object, Result] = check(
            clock, home, environment, terminals, parties.listen, path, account, model
        )
        return asyncio.run(question)

    return Setup(home, environment, parties, clock, record, pinned.PIN, pinned.RELEASE, prove)
