"""Darwin's process libraries, bound once: libproc and libc, each keeping the errno of the call that set it; and its
kqueue's word on a process's exit and on a file's writes."""

import ctypes
import ctypes.util
import os
import select
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn

if TYPE_CHECKING:
    # Only named in a signature: the hook shim imports this module, through hands.sessions.kernel, and asyncio is no
    # part of its start.
    import asyncio

libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)


def raise_errno(what: str) -> NoReturn:
    """[LAW:no-silent-failure] the call that just failed, raised with the errno it set."""
    failure = ctypes.get_errno()
    raise OSError(failure, f"{what} could not be read: {os.strerror(failure)}")


def own_rusage(flavor: int, info: ctypes.Structure) -> None:
    """This process's resource usage, read into `info` as `flavor`'s record lays it out."""
    if libproc.proc_pid_rusage(os.getpid(), flavor, ctypes.byref(info)) != 0:
        raise_errno("proc_pid_rusage")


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


def exited_unreaped(watch: select.kqueue, pid: int) -> None:
    """[LAW:single-enforcer] Return once the child `pid` has exited, `watch` armed with its exit, without reaping it: its
    pid is its own until its parent reaps it, so one the kernel says has exited already is one waiting to be reaped."""
    if exit_watched(watch, pid):
        # Asked again after each handler runs (PEP 475).
        _ = watch.control(None, 1)


def heard(watch: select.kqueue, holds: Callable[[], bool], let_go: Callable[[], None]) -> "asyncio.Future[None]":
    """[LAW:single-enforcer] The word `watch`, armed, waits for: done once an event read off it finds `holds` true, read
    on the running loop as the kqueue turns readable, so no thread waits on it. Once done or cancelled, `watch` is closed
    and `let_go` run."""
    import asyncio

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


def written_to(path: Path) -> "asyncio.Future[None]":
    """Done once anything is in `path`, a file that is there: written before this call, or after, as the kernel says
    (NOTE_WRITE, NOTE_EXTEND). Raises OSError for a file that cannot be opened or watched."""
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
        _ = made.pop_all()

    def holds() -> bool:
        return os.fstat(opened).st_size > 0

    written = heard(watch, holds, lambda: os.close(opened))
    # Asked once the watch is armed: what was written before it was is in the file already.
    if holds():
        written.set_result(None)
    return written
