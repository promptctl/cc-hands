"""Darwin's process libraries, bound once: libproc and libc, each keeping the errno of the call that set it."""

import ctypes
import ctypes.util
import os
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

