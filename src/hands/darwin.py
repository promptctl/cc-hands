"""Darwin's process libraries, bound once: libproc and libc, each keeping the errno of the call that set it; and its
kqueue's word on a process's exit."""

import ctypes
import ctypes.util
import os
import select
from typing import NoReturn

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
