"""A wait on what another party does, woken by that party: a test that waits on state it does not own is rung when the state
changes and looks again, and never wakes on a clock.

[LAW:no-ambient-temporal-coupling] a condition the other party owns has that party as its one owner of when it is true, so the
wait is made of the party's own signal. A poll is a bet on how long the party takes, and a loaded machine loses it. A wait that
never ends is ended by the suite's timeout, never by a deadline of its own."""

import asyncio
import os
import select
import stat
from collections.abc import Callable
from pathlib import Path
from typing import Self

# macOS's flag to open a path for events alone, which neither holds a file's volume busy nor reads it.
_EVENTS_ONLY = 0x8000

_VNODE = (
    select.KQ_NOTE_WRITE | select.KQ_NOTE_EXTEND | select.KQ_NOTE_DELETE | select.KQ_NOTE_RENAME | select.KQ_NOTE_ATTRIB
)


class Doorbell:
    """The ring a waiter is woken by: whoever changes what a test waits on rings it, and `until` looks again.

    Everything runs on the loop's thread, so nothing changes between a `check` that fails and the wait that follows it: a ring
    cannot fall in the gap. A ring from another thread is `loop.call_soon_threadsafe(bell.ring)`."""

    def __init__(self) -> None:
        self._waiting = list[asyncio.Future[None]]()

    def ring(self) -> None:
        """Every waiter looks again."""
        waiting, self._waiting = self._waiting, list[asyncio.Future[None]]()
        for waiter in waiting:
            # A waiter that was cancelled is done, and has nothing to look at.
            if not waiter.done():
                waiter.set_result(None)

    def after[**A, R](self, call: Callable[A, R]) -> Callable[A, R]:
        """`call` that rings once it has returned: a sink handed to code under test, for waiting on what it was given."""

        def rung(*args: A.args, **kwargs: A.kwargs) -> R:
            result = call(*args, **kwargs)
            self.ring()
            return result

        return rung

    async def until(self, check: Callable[[], bool]) -> None:
        """Until `check` holds, looked at again on each ring and at no other time."""
        while not check():
            waiter: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            self._waiting.append(waiter)
            await waiter


class Watch(Doorbell):
    """A doorbell the kernel rings: for every change under `roots` as other processes make it (a file or directory made, written,
    renamed or removed), and for the exit of a process it was told of.

    A `kqueue` the loop reads, as hands' own children are followed (src/hands/sessions/child.py). It is made before the party it
    watches starts, and watches each path from the moment it exists: a directory is watched before its entries are listed, so
    an entry made after the listing is a change to the directory, and one made before it is in the listing."""

    def __init__(self, *roots: Path) -> None:
        super().__init__()
        self._queue = select.kqueue()
        self._roots = roots
        self._fds = dict[Path, int]()
        self._exits = dict[int, asyncio.Future[None]]()
        self._watch_paths()
        asyncio.get_running_loop().add_reader(self._queue.fileno(), self._changed)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """The watch ended: nothing is rung after it."""
        _ = asyncio.get_running_loop().remove_reader(self._queue.fileno())
        self._queue.close()
        for fd in self._fds.values():
            os.close(fd)

    def exited(self, pid: int) -> asyncio.Future[None]:
        """Done once the process `pid` has exited. A process that is gone already, or exited and not yet reaped (which macOS
        attaches no event to, as src/hands/sessions/child.py says), is exited."""
        if (ended := self._exits.get(pid)) is not None:
            return ended
        ended = self._exits[pid] = asyncio.get_running_loop().create_future()
        try:
            _ = self._queue.control(
                [
                    select.kevent(
                        pid, select.KQ_FILTER_PROC, select.KQ_EV_ADD | select.KQ_EV_ONESHOT, select.KQ_NOTE_EXIT
                    )
                ],
                0,
            )
        except ProcessLookupError:
            ended.set_result(None)
        return ended

    def _changed(self) -> None:
        for event in self._queue.control(None, 64, 0):
            if event.filter == select.KQ_FILTER_PROC:
                if not (ended := self._exits[event.ident]).done():
                    ended.set_result(None)
            elif event.fflags & (select.KQ_NOTE_DELETE | select.KQ_NOTE_RENAME):
                # The path now names another file, or none: what is at it is watched afresh, and this one is let go.
                [path] = [path for path, fd in self._fds.items() if fd == event.ident]
                os.close(self._fds.pop(path))
        self._watch_paths()
        self.ring()

    def _watch_paths(self) -> None:
        """Every file and directory under the roots that is not yet watched."""
        found = list(self._roots)
        while found:
            path = found.pop()
            try:
                mode = path.lstat().st_mode
                if not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
                    continue
                if path not in self._fds:
                    # The directory is watched before it is listed, and a file once it exists.
                    fd = self._fds[path] = os.open(path, os.O_RDONLY | os.O_NONBLOCK | _EVENTS_ONLY)
                    _ = self._queue.control(
                        [select.kevent(fd, select.KQ_FILTER_VNODE, select.KQ_EV_ADD | select.KQ_EV_CLEAR, _VNODE)], 0
                    )
                if stat.S_ISDIR(mode):
                    found.extend(path.iterdir())
            except FileNotFoundError:
                # Gone as it was reached: whoever removed it rang the directory it was in.
                continue
