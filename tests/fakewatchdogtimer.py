"""A watchdog timer as values: what a run did with its countdown, in order (hands.daemon.watchdog.WatchdogTimer)."""

from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Literal, TextIO


@dataclass(frozen=True)
class Armed:
    """A countdown of `after`, ending in a dump into the file at `dump`."""

    after: timedelta
    dump: Path


@dataclass
class FakeWatchdogTimer:
    """A countdown that never runs out: each arm and disarm is kept in `history`, in the order the run made them, so a
    test reads when the run armed its watchdog, onto which file, and whether its end disarmed it after every arm."""

    history: list[Armed | Literal["disarmed"]] = field(default_factory=list)

    def arm(self, after: timedelta, dump: TextIO) -> None:
        self.history.append(Armed(after, Path(dump.name)))

    def disarm(self) -> None:
        self.history.append("disarmed")
