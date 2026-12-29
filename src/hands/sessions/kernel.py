"""`Processes` read from the kernel through libproc and sysctl, the sources ps and lsof read: the one adapter hands
reaches another process through."""

import asyncio
import ctypes
import errno
import os
import select
import signal
import struct
from collections.abc import Callable, Collection
from pathlib import Path

from hands.darwin import libc, libproc
from hands.kqueue import exit_watched, heard
from hands.sessions.processes import (
    ControllingTerminal,
    Pid,
    Process,
    StartedAs,
    TerminalProcess,
    Undescribed,
    parse_pid,
)


class KernelProcesses:
    """[LAW:effects-at-boundaries] the Mac's processes as its kernel says they stand."""

    @property
    def user(self) -> int:
        return os.geteuid()

    def table(self) -> dict[int, Process]:
        # Not kernel_task, pid 0, which is its own parent: without it every line of parents ends, at launchd.
        return {process.pid: process for process in _processes(_KERN_PROC_ALL, "kern.proc.all") if process.pid != 0}

    def starts(self, pids: Collection[int]) -> dict[int, float]:
        # Two sysctls a pid, tens of microseconds, so it is asked on the event loop and five times a second from the menu
        # bar alike.
        return {pid: start for pid in pids if (start := _process_start(pid)) is not None}

    def started_as(self, process: Process) -> StartedAs | Undescribed | None:
        return _described(process.pid, process.parent, lambda: _started_as(process.pid))

    def program_of(self, process: Process) -> Path | Undescribed | None:
        return _described(process.pid, process.parent, lambda: _program(process.pid))

    def open_files(self, process: Process) -> set[Path] | Undescribed | None:
        return _described(process.pid, process.parent, lambda: _open_files(process.pid))

    def directory_of(self, process: Process) -> Path | Undescribed | None:
        return _described(process.pid, process.parent, lambda: _cwd(process.pid))

    def interactive(self, process: TerminalProcess) -> bool | Undescribed | None:
        terminal = {process.tty, os.stat("/dev/tty").st_rdev}
        return _described(
            process.pid, process.parent, lambda: all(_device(process.pid, fd) in terminal for fd in (0, 1))
        )

    def signal_group(self, leader: Pid, signum: signal.Signals) -> bool:
        try:
            os.killpg(leader, signum)
        except ProcessLookupError:
            return False
        except PermissionError:
            # [LAW:one-source-of-truth] macOS answers EPERM wherever it signalled none of the group: where it may signal
            # none of them, and where every one has exited and is not yet reaped, which leaves nothing to signal.
            if not _processes((*_KERN_PROC_PGRP, leader), "kern.proc.pgrp"):
                return False
            raise
        return True

    def signal(self, pid: int, signum: signal.Signals) -> bool:
        # [LAW:parse-dont-validate] kill(0) and a negative pid signal a whole group, and kern.proc.pid answers for 0.
        pid = parse_pid(pid)
        # A process that has exited and is not yet reaped takes a signal, and nothing comes of it.
        if _process_start(pid) is None:
            return False
        try:
            os.kill(pid, signum)
        except ProcessLookupError:
            return False
        return True

    def exited(self, pid: Pid) -> "asyncio.Future[None]":
        # [LAW:single-enforcer] the kernel's own word that the process has exited, as hands.sessions.child hears its
        # children's: a kqueue's NOTE_EXIT, which is heard once.
        watch = select.kqueue()
        try:
            watched = exit_watched(watch, pid)
        except BaseException:
            watch.close()
            raise
        if watched:
            return heard(watch, lambda: True, lambda: None)
        watch.close()
        exited: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        exited.set_result(None)
        return exited


# [LAW:single-enforcer] the one KernelProcesses: the composition roots hand it on, and nothing else in src imports this
# module (tests/test_processes_boundary.py).
KERNEL = KernelProcesses()


def _process(
    flag: int, stat: int, pid: int, uid: int, parent: int, group: int, tty: int, foreground: int
) -> Process | None:
    """The process a kinfo_proc records; None for one that has exited, and is not yet reaped by its parent."""
    if stat == _SZOMB:
        return None
    return Process(pid, parent, uid, ControllingTerminal(tty, group == foreground) if flag & _P_CONTROLT else None)


# sysctl kern.proc.all: one struct kinfo_proc of 648 bytes per process; its extern_proc's p_flag, p_stat and p_pid, then its
# eproc's effective uid (e_ucred.cr_uid), parent's pid, process group, controlling terminal's device, and the
# terminal's foreground process group (e_tpgid), at these offsets. The effective uid, not the real: /usr/bin/login, which
# a terminal app starts each tab through, is set-uid root, and runs as root under the user's real uid.
_KERN_PROC_ALL = (1, 14, 0)  # CTL_KERN, KERN_PROC, KERN_PROC_ALL
_KINFO_PROC = struct.Struct("=32xib3xi376xI136xii4xii68x")
_P_CONTROLT = 0x2
# p_stat of a process that has exited, which the kernel still records until its parent reaps it: [LAW:one-source-of-truth]
# gone, as libproc, which has nothing on it, has every other question about it answered.
_SZOMB = 5
# kern.proc.pgrp.<leader>: a struct kinfo_proc for each process in the group, one that has exited among them until it is
# reaped.
_KERN_PROC_PGRP = (1, 14, 2)  # CTL_KERN, KERN_PROC, KERN_PROC_PGRP
# kern.proc.pid.<pid>: the same `struct kinfo_proc`, the record ps itself reads, or none for a pid no process has. It
# opens with the process's start, a `struct timeval`: 8 bytes of seconds, then 4 of microseconds; its p_stat is at 36.
_KERN_PROC_PID = (1, 14, 1)  # CTL_KERN, KERN_PROC, KERN_PROC_PID
_START = struct.Struct("=qi24xb")
# libproc: struct proc_bsdinfo (136 bytes), asked only whether a process still exists, struct proc_vnodepathinfo
# (two vnode_info_path of 1176 bytes, the cwd's first, its path after a 152-byte vnode_info), and struct
# vnode_fdinfowithpath (a 24-byte proc_fileinfo, then a vnode_info_path), whose vnode's vinfo_stat has st_rdev at 116, a dev_t as e_tdev is.
_PROC_PIDTBSDINFO, _BSDINFO_SIZE = 3, 136
_PROC_PIDVNODEPATHINFO, _VNODEPATHINFO_SIZE, _CWD_PATH_AT, _MAXPATHLEN = 9, 2352, 152, 1024
_PROC_PIDFDVNODEPATHINFO, _FDVNODEPATHINFO_SIZE = 2, 1200
_FD_RDEV = struct.Struct("=140xi1056x")
# proc_pidpath's room, PROC_PIDPATHINFO_MAXSIZE.
_PIDPATH_SIZE = 4 * _MAXPATHLEN
# kern.procargs2.<pid>: argc, the path the process was exec'd by as execve was given it, padding, its arguments, and
# its environment, each string ending in a NUL.
_KERN_PROCARGS2 = (1, 49)  # CTL_KERN, KERN_PROCARGS2
_ARGC = struct.Struct("=i")
# How many times a read is sized again where what it reads grew past its size between the sizing and the read, as the
# table does when processes start then, before it is refused: one that outgrows each new size is a Mac starting
# processes faster than they can be listed.
_RESIZES = 4


def _processes(mib: tuple[int, ...], call: str) -> list[Process]:
    """The processes sysctl records under `mib`, each a struct kinfo_proc, less those that have exited."""
    try:
        records = _sysctl(mib, call)
    except _Refused as refused:
        raise OSError(refused.errno, f"{call} could not be read: {os.strerror(refused.errno)}") from None
    if len(records) % _KINFO_PROC.size:
        # A record of another size is a kernel whose struct is not the one laid out below; no errno says so.
        raise OSError(
            f"{call} gave {len(records)} bytes, not a whole number of this kernel's {_KINFO_PROC.size}-byte kinfo_proc"
        )
    return [process for fields in _KINFO_PROC.iter_unpack(records) if (process := _process(*fields)) is not None]


def _process_start(pid: int) -> float | None:
    try:
        record = _sysctl((*_KERN_PROC_PID, pid), "kern.proc.pid")
    except _Refused as refused:
        # [LAW:no-silent-failure] the kernel refusing a question it always answers is raised, never taken for "gone".
        raise OSError(
            refused.errno, f"sysctl could not say when pid {pid} started: {os.strerror(refused.errno)}"
        ) from None
    if not record:
        return None
    seconds, microseconds, stat = _START.unpack_from(record)
    return None if stat == _SZOMB else seconds + microseconds / 1_000_000


def _sysctl(mib: tuple[int, ...], call: str) -> bytes:
    """What sysctl says of `mib`, read whole: sized first, then read again at its new size wherever it grew between the
    two calls, as processes started then grow the table and an exec grows a process's arguments. Refused as `call`."""
    name = (ctypes.c_int * len(mib))(*mib)
    for _ in range(_RESIZES):
        size = ctypes.c_size_t(0)
        if libc.sysctl(name, len(mib), None, ctypes.byref(size), None, 0) != 0:
            break
        record = ctypes.create_string_buffer(size.value)
        if libc.sysctl(name, len(mib), record, ctypes.byref(size), None, 0) == 0:
            return record.raw[: size.value]
        if ctypes.get_errno() != errno.ENOMEM:
            break
    raise _Refused(call, ctypes.get_errno())


def _described[T](pid: int, parent: int, read: Callable[[], T]) -> T | Undescribed | None:
    """What `read` reads of pid from the kernel; None if pid has exited since it was listed, and the refusal if the
    kernel would not say.

    [LAW:single-enforcer] the one place a question about a process that ran when it was listed is told apart from one
    the kernel refused, whichever call it refused.
    """
    try:
        return read()
    except _Refused as refused:
        # libproc has nothing on a process that exited, or is a zombie waiting on its parent.
        probe = ctypes.create_string_buffer(_BSDINFO_SIZE)
        if (
            libproc.proc_pidinfo(pid, _PROC_PIDTBSDINFO, 0, probe, _BSDINFO_SIZE) <= 0
            and ctypes.get_errno() == errno.ESRCH
        ):
            return None
        # [LAW:no-silent-failure] anything else is the kernel refusing a question about one of this user's own processes.
        return Undescribed(pid, parent, refused.call, refused.errno)


def _cwd(pid: int) -> Path:
    # A directory removed since the process moved into it is still named by the path it had.
    return Path(
        os.fsdecode(
            _string(
                _pidinfo(pid, _PROC_PIDVNODEPATHINFO, _VNODEPATHINFO_SIZE).raw[
                    _CWD_PATH_AT : _CWD_PATH_AT + _MAXPATHLEN
                ]
            )
        )
    )


def _open_files(pid: int) -> set[Path]:
    # PROC_PIDLISTFDS returns (fd, kind) pairs. Only PROX_FDTYPE_VNODE (1) has a filesystem path.
    size: int = libproc.proc_pidinfo(pid, 1, 0, None, 0)
    if size <= 0:
        raise _Refused("proc_pidinfo list files", ctypes.get_errno())
    while True:
        buf = ctypes.create_string_buffer(size + 512)
        filled: int = libproc.proc_pidinfo(pid, 1, 0, buf, len(buf))
        if filled <= 0:
            raise _Refused("proc_pidinfo list files", ctypes.get_errno())
        if filled < len(buf):
            break
        size *= 2
    paths: set[Path] = set()
    data = buf.raw
    for offset in range(0, filled, 8):
        entry: tuple[int, int] = struct.unpack_from("=iI", data, offset)
        fd, kind = entry
        if kind == 1 and (record := _vnode(pid, fd)) is not None:
            path = _string(record[-_MAXPATHLEN:])
            if path:
                paths.add(Path(os.fsdecode(path)))
    return paths


def _device(pid: int, fd: int) -> int | None:
    """The device a file pid has open as fd is, as `st_rdev`; None for a pipe, a socket, or an fd it has not open."""
    record = _vnode(pid, fd)
    return _FD_RDEV.unpack(record)[0] if record is not None else None


def _vnode(pid: int, fd: int) -> bytes | None:
    record = ctypes.create_string_buffer(_FDVNODEPATHINFO_SIZE)
    filled = libproc.proc_pidfdinfo(pid, fd, _PROC_PIDFDVNODEPATHINFO, record, _FDVNODEPATHINFO_SIZE)
    if filled <= 0:
        failure = ctypes.get_errno()
        # EBADF is an fd that is no file, or no fd at all: nothing a terminal is.
        if failure == errno.EBADF:
            return None
        raise _Refused(f"proc_pidfdinfo of fd {fd}", failure)
    if filled != _FDVNODEPATHINFO_SIZE:
        raise OSError(
            f"proc_pidfdinfo gave {filled} bytes for fd {fd} of pid {pid}, where this kernel's struct was taken to be {_FDVNODEPATHINFO_SIZE}"
        )
    return record.raw


def _program(pid: int) -> Path:
    # ENOENT for a program deleted since it started: the kernel keeps the file, and no name for it.
    record = ctypes.create_string_buffer(_PIDPATH_SIZE)
    if libproc.proc_pidpath(pid, record, _PIDPATH_SIZE) <= 0:
        raise _Refused("proc_pidpath", ctypes.get_errno())
    return Path(os.fsdecode(record.value))


def _started_as(pid: int) -> StartedAs:
    raw = _sysctl((*_KERN_PROCARGS2, pid), "kern.procargs2")
    (argc,) = _ARGC.unpack_from(raw) if len(raw) >= _ARGC.size else (-1,)
    path, ended, rest = raw[_ARGC.size :].partition(b"\0")
    strings = rest.lstrip(b"\0").split(b"\0")
    if not ended or not 0 <= argc <= len(strings):
        # A record of another shape is a kernel whose layout is not the one laid out above; no errno says so.
        raise OSError(
            f"kern.procargs2 gave {len(raw)} bytes for pid {pid}, not argc, a path, and argc strings after it"
        )
    # The environment runs from after the arguments to the first empty string.
    after = strings[argc:]
    entries = after[: after.index(b"")] if b"" in after else after
    arguments = tuple(os.fsdecode(argument) for argument in strings[1:argc])
    return StartedAs(
        Path(os.fsdecode(path)),
        arguments,
        {name: value for name, _, value in (os.fsdecode(entry).partition("=") for entry in entries)},
    )


def _string(raw: bytes) -> bytes:
    return raw.split(b"\0", 1)[0]


class _Refused(Exception):
    """A call the kernel answered with an errno."""

    def __init__(self, call: str, errno: int) -> None:
        super().__init__(call, errno)
        self.call = call
        self.errno = errno


def _pidinfo(pid: int, flavor: int, size: int) -> ctypes.Array[ctypes.c_char]:
    record = ctypes.create_string_buffer(size)
    filled = libproc.proc_pidinfo(pid, flavor, 0, record, size)
    if filled <= 0:
        raise _Refused(f"proc_pidinfo flavor {flavor}", ctypes.get_errno())
    if filled != size:
        # A record of another size is a kernel whose struct is not the one laid out above; no errno says so.
        raise OSError(
            f"proc_pidinfo flavor {flavor} gave {filled} bytes for pid {pid}, where this kernel's struct was taken to be {size}"
        )
    return record
