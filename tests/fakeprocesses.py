"""`Processes` as values a test sets: a table of processes, each with the facts the kernel answers from, and the signals sent
to them."""

import asyncio
import errno
import os
import signal
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import NoReturn, override

from hands.sessions.processes import (
    ControllingTerminal,
    Pid,
    Process,
    StartedAs,
    TerminalProcess,
    Undescribed,
    parse_pid,
)

LAUNCHD = 1
KILL = "kill"
# The watch on a process's exit, as the kernel refuses a kqueue's kevent.
WATCH = "kevent"
PIDPATH = "proc_pidpath"
PROCARGS2 = "kern.procargs2"
VNODEPATHINFO = "proc_pidinfo flavor 9"

# The user a fake's processes run as, and hands with them, unless a test names another.
USER = 501
# The device of /dev/tty, the name each process has for its own controlling terminal: major 2, minor 0.
DEV_TTY = 2 << 24
# The call that says when a process started, as the OSError it raises names it.
PROC_PID = "kern.proc.pid"


def fd_info(fd: int) -> str:
    """The call that says which file a process has open as `fd`."""
    return f"proc_pidfdinfo of fd {fd}"


@dataclass(frozen=True)
class Running:
    """A process in a fake table, as the facts the kernel answers from."""

    pid: int
    parent: int = LAUNCHD
    uid: int = USER
    terminal: ControllingTerminal | None = None
    # When it started, in wall-clock seconds: long before anything a test writes, unless it says otherwise.
    start: float = 0.0
    cwd: Path = Path("/")
    # The executable reported by the process host, and the invocation path if different.
    path: Path = Path("/bin/sh")
    invoked_as: Path | None = None
    arguments: tuple[str, ...] = ()
    environment: Mapping[str, str] = field(default_factory=dict[str, str])
    # The device of the file it has open as its stdin and as its stdout, as `st_rdev`; None for a pipe, or none open.
    stdin: int | None = None
    stdout: int | None = None
    # Each call the kernel refuses about it, with the errno it refuses with: as kern.procargs2 refuses one caught
    # mid-exec, kill another user's process, and kern.proc.pid any other process in a sandbox that holds a run to itself.
    refused: Mapping[str, int] = field(default_factory=dict[str, int])
    # The signals it catches and lives on; any other ends it.
    caught: frozenset[signal.Signals] = frozenset()
    # The leader of the process group it is in, where that is another, as a shell's background job is in the shell's.
    leader: int | None = None
    files: frozenset[Path] = frozenset()

    @property
    def group(self) -> int:
        """The process group it is in, by its leader's pid."""
        return self.pid if self.leader is None else self.leader


@dataclass(frozen=True)
class Group:
    """A process group, by its leader's pid, as a signal sent to it names it."""

    leader: int


@dataclass
class FakeProcesses:
    """[LAW:one-source-of-truth] one table of `Running` values, which every question is answered from."""

    running: dict[int, Running]
    user: int = USER
    # Every signal sent through it, to a pid or a group, that had a process or not, in order.
    signalled: list[tuple[int | Group, signal.Signals]] = field(
        default_factory=list[tuple[int | Group, signal.Signals]]
    )
    # The watches on each running process's exit, each done as it ends.
    _watches: dict[int, list[asyncio.Future[None]]] = field(default_factory=dict[int, list[asyncio.Future[None]]])

    def add(self, *running: Running) -> None:
        self.running.update((each.pid, each) for each in running)

    def end(self, pid: int) -> None:
        """The process exits and is reaped: the kernel has nothing more of it, and each watch on it is done."""
        self.gone(pid)
        self.heard(pid)

    def gone(self, pid: int) -> None:
        """The process exits and is reaped, the word of its exit still on its way to each watch on it."""
        del self.running[pid]

    def heard(self, pid: int) -> None:
        """The word of the process's exit reaches each watch on it."""
        for watch in self._watches.pop(pid, []):
            if not watch.done():
                watch.set_result(None)

    def table(self) -> dict[int, Process]:
        return {each.pid: Process(each.pid, each.parent, each.uid, each.terminal) for each in self.running.values()}

    def starts(self, pids: Collection[int]) -> dict[int, float]:
        for pid in pids:
            if (refusal := self._refusal(pid, PROC_PID)) is not None:
                raise OSError(refusal, f"sysctl could not say when pid {pid} started: {os.strerror(refusal)}")
        return {pid: self.running[pid].start for pid in pids if pid in self.running}

    def started_as(self, process: Process) -> StartedAs | Undescribed | None:
        match self._described(process.pid, PROCARGS2):
            case Running(path=path, invoked_as=invoked_as, arguments=arguments, environment=environment):
                return StartedAs(invoked_as or path, arguments, environment)
            case other:
                return other

    def program_of(self, process: Process) -> Path | Undescribed | None:
        match self._described(process.pid, PIDPATH):
            case Running(path=path):
                return path
            case other:
                return other

    def open_files(self, process: Process) -> set[Path] | Undescribed | None:
        result = self._described(process.pid, "open files")
        return set(result.files) if isinstance(result, Running) else result

    def directory_of(self, process: Process) -> Path | Undescribed | None:
        match self._described(process.pid, VNODEPATHINFO):
            case Running(cwd=cwd):
                return cwd
            case other:
                return other

    def interactive(self, process: TerminalProcess) -> bool | Undescribed | None:
        # As the kernel reads them: fd 0's file, then fd 1's, each its terminal under its device or /dev/tty's.
        match (self._described(process.pid, fd_info(0)), self._described(process.pid, fd_info(1))):
            case (Running(stdin=stdin, stdout=stdout), Running()):
                return {stdin, stdout} <= {process.tty, DEV_TTY}
            case (Undescribed() as refused, _) | (_, Undescribed() as refused):
                return refused
            case _:
                return None

    def _sent(self, to: int | Group, reached: Sequence[Running], signum: signal.Signals) -> bool:
        """[LAW:single-enforcer] a signal sent: recorded, and ending each process it reached that does not catch it;
        whether it reached any."""
        self.signalled.append((to, signum))
        for each in reached:
            if signum not in each.caught:
                self.end(each.pid)
        return bool(reached)

    def signal_group(self, leader: Pid, signum: signal.Signals) -> bool:
        # As macOS's killpg sends it: to each process of the group it may signal, refused only where it may signal none.
        members = [each.pid for each in self.running.values() if each.group == leader]
        refusals = {pid: refusal for pid in members if (refusal := self._refusal(pid, KILL)) is not None}
        if (reached := [self.running[pid] for pid in members if pid not in refusals]) or not members:
            return self._sent(Group(leader), reached, signum)
        # As os.killpg raises it, naming nothing but the errno.
        refusal = refusals[members[0]]
        raise OSError(refusal, os.strerror(refusal))

    def signal(self, pid: int, signum: signal.Signals) -> bool:
        pid = parse_pid(pid)
        if (refusal := self._refusal(pid, KILL)) is not None:
            # As os.kill raises it, naming nothing but the errno.
            raise OSError(refusal, os.strerror(refusal))
        return self._sent(pid, [sent] if (sent := self.running.get(pid)) is not None else [], signum)

    def exited(self, pid: Pid) -> asyncio.Future[None]:
        if (refusal := self._refusal(pid, WATCH)) is not None:
            raise OSError(refusal, os.strerror(refusal))
        watch: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        if pid in self.running:
            self._watches.setdefault(pid, []).append(watch)
        else:
            watch.set_result(None)
        return watch

    def _refusal(self, pid: int, call: str) -> int | None:
        found = self.running.get(pid)
        return None if found is None else found.refused.get(call)

    def _described(self, pid: int, call: str) -> Running | Undescribed | None:
        found = self.running.get(pid)
        if found is None or call not in found.refused:
            return found
        return Undescribed(found.pid, found.parent, call, found.refused[call])


class RefusingTable(FakeProcesses):
    """Processes whose table the kernel refuses, as the Processes interface declares it may."""

    @override
    def table(self) -> NoReturn:
        raise OSError(errno.EPERM, "kern.proc.all could not be read: Operation not permitted")


def processes(*running: Running) -> FakeProcesses:
    """A fake table holding launchd, root's, which the kernel will not say what it runs or where, nor signal, and
    `running`."""
    launchd = Running(
        LAUNCHD, parent=0, uid=0, refused={PROCARGS2: errno.EINVAL, VNODEPATHINFO: errno.EPERM, KILL: errno.EPERM}
    )
    return FakeProcesses({LAUNCHD: launchd} | {each.pid: each for each in running})
