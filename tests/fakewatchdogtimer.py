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
    test reads when the run armed its watchdog, onto which file, and whether its end disarmed it after every arm.

    [LAW:no-silent-failure] it holds the run to the dump's lifetime as the real timer needs it: an arm onto a closed dump
    is refused, as faulthandler refuses it, and so is a disarm that finds the dump closed while its countdown ran, which
    faulthandler would not notice, writing a hang's tracebacks through a closed descriptor."""

    history: list[Armed | Literal["disarmed"]] = field(default_factory=list)
    counting_onto: TextIO | None = field(default=None, init=False)

    def arm(self, after: timedelta, dump: TextIO) -> None:
        if dump.closed:
            raise ValueError("I/O operation on closed file")
        self.history.append(Armed(after, Path(dump.name)))
        self.counting_onto = dump

    def disarm(self) -> None:
        if self.counting_onto is not None and self.counting_onto.closed:
            raise ValueError(f"{self.counting_onto.name} was closed while its countdown ran")
        self.history.append("disarmed")
        self.counting_onto = None
