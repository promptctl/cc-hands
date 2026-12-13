"""The kernel's word, through a kqueue, on a process's exit, a signal's coming and a file's writes, heard hands' one
way."""

from __future__ import annotations

import asyncio
import os
import select
import sys
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path


def exit_watched(watch: select.kqueue, pid: int) -> bool:
    """[LAW:single-enforcer] `watch` armed with the exit of the process `pid`, its NOTE_EXIT read once from it: True once
    it is armed, and False for a process that has exited already. macOS attaches no NOTE_EXIT to a process that has
    exited and is not yet reaped: it answers ESRCH, as for one that is gone."""
    try:
        _ = watch.control(
            [select.kevent(pid, select.KQ_FILTER_PROC, select.KQ_EV_ADD | select.KQ_EV_ONESHOT, select.KQ_NOTE_EXIT)], 0
        )
    except ProcessLookupError:
        return False
    return True


def signal_watched(watch: select.kqueue, signum: int) -> None:
    """[LAW:single-enforcer] `watch` armed with each coming of the signal `signum`: kqueue(2) records each, alongside
    the signal's handler, and wakes whatever waits on `watch`."""
    _ = watch.control([select.kevent(signum, select.KQ_FILTER_SIGNAL, select.KQ_EV_ADD)], 0)


def exited_unreaped(watch: select.kqueue, pid: int) -> None:
    """[LAW:single-enforcer] Return once the child `pid` has exited, `watch` armed with its exit, without reaping it: its
    pid is its own until its parent reaps it, so one the kernel says has exited already is one waiting to be reaped. Any
    other event armed on `watch` wakes the wait, which goes on to the exit: a signal armed there has its handler run as
    it comes, however near the wait's start it came."""
    if exit_watched(watch, pid):
        # Asked again after each handler runs (PEP 475), and after each event that is not the exit.
        while (event := watch.control(None, 1)[0]).filter != select.KQ_FILTER_PROC or event.ident != pid:
            pass


def heard(watch: select.kqueue, holds: Callable[[], bool], let_go: Callable[[], None]) -> asyncio.Future[None]:
    """[LAW:single-enforcer] The word `watch`, armed, waits for: done once an event read off it finds `holds` true, read
    on the running loop as the kqueue turns readable, so no thread waits on it. Once done or cancelled, `watch` is closed
    and `let_go` run."""
    loop = asyncio.get_running_loop()
    done: asyncio.Future[None] = loop.create_future()

    def readable() -> None:
        # The event read off the kqueue, which then reads as quiet until the next.
        _ = watch.control(None, 1, 0)
        # A watch cancelled after its event was read, and before it was let go of, is done already.
        if not done.done() and holds():
            done.set_result(None)

    def unwatched(_done: asyncio.Future[None]) -> None:
        _ = loop.remove_reader(watch.fileno())
        watch.close()
        let_go()

    loop.add_reader(watch.fileno(), readable)
    done.add_done_callback(unwatched)
    return done


def directory_watched(watch: select.kqueue, directory: int) -> None:
    """[LAW:single-enforcer] `watch` armed with each change to the open directory `directory`: an entry made, removed or
    renamed in it (NOTE_WRITE), and the directory's own removal or move (NOTE_DELETE, NOTE_RENAME)."""
    _ = watch.control(
        [
            select.kevent(
                directory,
                select.KQ_FILTER_VNODE,
                select.KQ_EV_ADD | select.KQ_EV_CLEAR,
                select.KQ_NOTE_WRITE | select.KQ_NOTE_DELETE | select.KQ_NOTE_RENAME,
            )
        ],
        0,
    )


def written_to(path: Path) -> asyncio.Future[None]:
    """Done once anything is in `path`, a file that is there: written before this call, or after, as the kernel says
    (NOTE_WRITE, NOTE_EXTEND). Raises OSError for a file that cannot be opened or watched."""
    if sys.platform == "linux":
        from hands import inotify

        return inotify.written_to(path)
    with ExitStack() as made:
        opened = os.open(path, os.O_RDONLY)
        _ = made.callback(os.close, opened)
        watch = select.kqueue()
        _ = made.callback(watch.close)
        _ = watch.control(
            [
                select.kevent(
                    opened,
                    select.KQ_FILTER_VNODE,
                    select.KQ_EV_ADD | select.KQ_EV_CLEAR,
                    select.KQ_NOTE_WRITE | select.KQ_NOTE_EXTEND,
                )
            ],
            0,
        )

        def holds() -> bool:
            return os.fstat(opened).st_size > 0

        # Let go of only once `heard` holds them, closing both as it is done.
        written = heard(watch, holds, lambda: os.close(opened))
        _ = made.pop_all()
    # Asked once the watch is armed: what was written before it was is in the file already.
    if holds():
        written.set_result(None)
    return written
