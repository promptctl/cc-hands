"""The wait on a child's exit (hands.kqueue.exited_unreaped), on a child of the test's own: woken by another event armed on
its watch, it goes on, and returns once it has read the exit. Outside: it starts a process."""

import os
import select
import signal
import subprocess
import sys
from contextlib import closing

import pytest

from hands import kqueue

pytestmark = pytest.mark.outside


def test_a_signal_armed_on_the_watch_wakes_the_wait_which_returns_only_once_it_has_read_the_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    child = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE)
    assert child.stdin is not None
    stdin = child.stdin
    watched = kqueue.exit_watched

    def ended_once_watched(watch: select.kqueue, pid: int) -> bool:
        # The child is ended only once its exit is armed, behind the signal's event the wait then reads first.
        armed = watched(watch, pid)
        stdin.close()
        return armed

    monkeypatch.setattr(kqueue, "exit_watched", ended_once_watched)
    # As the brain's pane handles its hangup (hands.brain.pane): by a handler, its event armed on the wait's watch.
    previous = signal.signal(signal.SIGUSR1, lambda _signal, _frame: None)
    try:
        with closing(select.kqueue()) as watch:
            _ = watch.control([select.kevent(signal.SIGUSR1, select.KQ_FILTER_SIGNAL, select.KQ_EV_ADD)], 0)
            os.kill(os.getpid(), signal.SIGUSR1)
            kqueue.exited_unreaped(watch, child.pid)
            # Reaped only now, so an exit the wait left unread would be on the watch still.
            _ = child.wait()
            assert select.KQ_FILTER_PROC not in [event.filter for event in watch.control(None, 2, 0)]
    finally:
        _ = signal.signal(signal.SIGUSR1, previous)
