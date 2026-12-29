"""Linux processes from /proc, with pidfds for exit notification and single-process signals."""

import asyncio
import errno
import os
import select
import signal
import stat
import sys
from collections.abc import Callable, Collection, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from hands.sessions.processes import (
    ControllingTerminal,
    Pid,
    Process,
    StartedAs,
    TerminalProcess,
    Undescribed,
    parse_pid,
)

# The Apple type-checking host lacks the Linux stdlib declarations for these two syscalls.
if TYPE_CHECKING and sys.platform != "linux":

    def pidfd_open(pid: int, /) -> int: ...
    def pidfd_send_signal(fd: int, signum: signal.Signals, /) -> None: ...
else:
    from os import pidfd_open
    from signal import pidfd_send_signal


@dataclass(frozen=True)
class _Stat:
    parent: int
    group: int
    terminal: ControllingTerminal | None
    started: int


def _stat(directory: Path) -> _Stat | None:
    try:
        raw = (directory / "stat").read_bytes()
    except (FileNotFoundError, ProcessLookupError):
        return None
    # The second field is parenthesized. Linux allows spaces, newlines and ')' in the process name.
    fields = raw.rsplit(b") ", 1)[1].split()
    if fields[0] in (b"Z", b"X"):
        return None
    parent, group, _, tty, foreground = map(int, fields[1:6])
    terminal = ControllingTerminal(tty & 0xFFFFFFFF, group == foreground) if tty else None
    return _Stat(parent, group, terminal, int(fields[19]))


def _entries() -> Iterator[tuple[int, Path]]:
    for directory in Path("/proc").iterdir():
        if directory.name.isdecimal():
            yield int(directory.name), directory


def live_group(leader: int) -> bool:
    return any((row := _stat(directory)) is not None and row.group == leader for _, directory in _entries())


def _describe[T](pid: int, parent: int, what: str, read: Callable[[Path], T]) -> T | Undescribed | None:
    directory = Path("/proc") / str(pid)
    before = _stat(directory)
    if before is None or before.parent != parent:
        return None
    try:
        value = read(directory)
    except OSError as error:
        if _stat(directory) != before:
            return None
        return Undescribed(pid, parent, what, error.errno or errno.EIO)
    after = _stat(directory)
    return value if after is not None and (before.parent, before.started) == (after.parent, after.started) else None


def _started_as(directory: Path) -> StartedAs:
    args = (directory / "cmdline").read_bytes().removesuffix(b"\0").split(b"\0")
    if not args[0]:
        raise OSError(errno.EIO, "the process has no command line")
    path, *arguments = map(os.fsdecode, args)
    env = (directory / "environ").read_bytes().split(b"\0")
    environment = dict(os.fsdecode(field).split("=", 1) for field in env if b"=" in field)
    return StartedAs(Path(path), tuple(arguments), environment)


def _exited(fd: int) -> bool:
    watch = select.poll()
    watch.register(fd, select.POLLIN)
    return bool(watch.poll(0))


class LinuxProcesses:
    def __init__(self) -> None:
        self._ticks = os.sysconf("SC_CLK_TCK")
        self._boot = next(
            int(line.split()[1]) for line in Path("/proc/stat").read_bytes().splitlines() if line.startswith(b"btime ")
        )

    @property
    def user(self) -> int:
        return os.geteuid()

    def table(self) -> dict[int, Process]:
        result: dict[int, Process] = {}
        for pid, directory in _entries():
            row = _stat(directory)
            if row is None:
                continue
            try:
                status = (directory / "status").read_bytes()
            except (FileNotFoundError, ProcessLookupError):
                continue
            uid = next(int(line.split()[2]) for line in status.splitlines() if line.startswith(b"Uid:"))
            result[pid] = Process(pid, row.parent, uid, row.terminal)
        return result

    def starts(self, pids: Collection[int]) -> dict[int, float]:
        return {
            pid: self._boot + row.started / self._ticks
            for pid in pids
            if (row := _stat(Path("/proc") / str(pid))) is not None
        }

    def started_as(self, process: Process) -> StartedAs | Undescribed | None:
        return _describe(process.pid, process.parent, "cmdline/environ", _started_as)

    def program_of(self, process: Process) -> Path | Undescribed | None:
        def program(directory: Path) -> Path:
            target = (directory / "exe").readlink()
            if not target.exists():
                raise FileNotFoundError(errno.ENOENT, "the process executable is no longer present")
            return target

        return _describe(process.pid, process.parent, "exe", program)

    def open_files(self, process: Process) -> set[Path] | Undescribed | None:
        def files(directory: Path) -> set[Path]:
            paths: set[Path] = set()
            for fd in (directory / "fd").iterdir():
                try:
                    path = fd.readlink()
                except FileNotFoundError:
                    continue
                if path.is_absolute():
                    paths.add(path)
            return paths

        return _describe(process.pid, process.parent, "fd", files)

    def directory_of(self, process: Process) -> Path | Undescribed | None:
        return _describe(process.pid, process.parent, "cwd", lambda directory: (directory / "cwd").readlink())

    def interactive(self, process: TerminalProcess) -> bool | Undescribed | None:
        devices = {process.tty, os.stat("/dev/tty").st_rdev}

        def attached(directory: Path) -> bool:
            files = ((directory / "fd" / str(fd)).stat() for fd in (0, 1))
            return all(stat.S_ISCHR(info.st_mode) and info.st_rdev in devices for info in files)

        return _describe(process.pid, process.parent, "fd", attached)

    def signal_group(self, leader: Pid, signum: signal.Signals) -> bool:
        if not live_group(parse_pid(leader)):
            return False
        try:
            os.killpg(leader, signum)
        except ProcessLookupError:
            return False
        return True

    def signal(self, pid: int, signum: signal.Signals) -> bool:
        try:
            fd = pidfd_open(parse_pid(pid))
        except ProcessLookupError:
            return False
        try:
            if _exited(fd):
                return False
            pidfd_send_signal(fd, signum)
            return True
        except ProcessLookupError:
            return False
        finally:
            os.close(fd)

    def exited(self, pid: Pid) -> asyncio.Future[None]:
        loop = asyncio.get_running_loop()
        done: asyncio.Future[None] = loop.create_future()
        try:
            fd = pidfd_open(parse_pid(pid))
        except ProcessLookupError:
            done.set_result(None)
            return done

        def exited() -> None:
            if not done.done():
                done.set_result(None)

        def release(_done: asyncio.Future[None]) -> None:
            _ = loop.remove_reader(fd)
            os.close(fd)

        try:
            if _exited(fd):
                done.set_result(None)
                os.close(fd)
            else:
                loop.add_reader(fd, exited)
                done.add_done_callback(release)
        except BaseException:
            os.close(fd)
            raise
        return done
