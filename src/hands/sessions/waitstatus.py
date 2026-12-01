"""How a process ended, as its wait status says it: it exited, with its code, or a signal ended it.

A leaf, of the standard library alone: the brain's pane, which hands' own Python runs isolated (hands.brain.pane), holds
fritter's end in these types, as hands holds each of its children's (hands.sessions.child).
"""

import signal
from dataclasses import dataclass


@dataclass(frozen=True)
class Exited:
    code: int


@dataclass(frozen=True)
class Signalled:
    """Ended by a signal: of hands' own children, one hands did not send it (hands.sessions.child)."""

    signal: signal.Signals


def ended(returncode: int) -> Exited | Signalled:
    """How a process ended, from its return code as `Popen` and `os.waitstatus_to_exitcode` decode its wait status: its
    exit code, or the signal that ended it, negated."""
    if returncode >= 0:
        return Exited(returncode)
    return Signalled(signal.Signals(-returncode))
