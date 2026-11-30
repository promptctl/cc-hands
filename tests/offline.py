"""[LAW:single-enforcer] the one owner of the hold that keeps a test run off the network and the machine's Claude Code
policy out of it: the profile, the first macOS whose sandbox applies it faithfully, and applying it. hands' run takes it
from here (conftest) once its fetches are done; wake-training's suite loads this file by path; fritter's Go tests read
the profile and SANDBOXED_MACOS from here. Standard library and pytest only, so any of the repository's Python suites
can load it."""

import ctypes
import errno
import os
import socket
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest

# The sandbox profile a test run is held to.
OFFLINE = Path(__file__).with_name("offline.sb")
# What the unit layer is held to on top of OFFLINE: nothing outside the process, and the fetched weights unread.
UNIT = Path(__file__).with_name("unit.sb")
# The first macOS whose sandbox holds a run to OFFLINE without refusing loopback: on macOS 14, CI's macos-14 refused
# some ten tests' binds and connects on 127.0.0.1 with EPERM on every run, under this profile and under Bazel's.
SANDBOXED_MACOS = 15
# Where Claude Code reads a machine's policy on macOS (docs/claude-code-behavior.md, machine policy): the folder of its
# settings, their drop-ins and its MCP config, and its MDM plists, the machine's and each account's. OFFLINE has each read
# as absent.
POLICY_FOLDER = Path("/Library/Application Support/ClaudeCode")
MANAGED_PREFERENCES = Path("/Library/Managed Preferences")
POLICY_PLIST = "com.anthropic.claudecode.plist"
# TEST-NET-1 (RFC 5737), routed nowhere: outside the sandbox a connection to it times out, inside it the OS refuses it
# at once.
UNROUTED = ("192.0.2.1", 443)


def sandboxable(release: str) -> None:
    """[LAW:no-silent-failure] a macOS `release` whose sandbox cannot hold a run offline stops it before any test,
    saying why, never a run whose loopback connections fail at random."""
    if int(release.split(".")[0]) < SANDBOXED_MACOS:
        raise pytest.UsageError(
            f"the run holds itself offline with macOS's sandbox, which refuses loopback at random before macOS {SANDBOXED_MACOS}: this is macOS {release}"
        )


@dataclass(frozen=True)
class Unit:
    """The unit layer's hold, which a run takes in place of OFFLINE: `weights` are the folders its fetched speech models are
    read from, each refused to the run so no test loads a model."""

    weights: tuple[Path, ...]


def hold(unit: Unit | None = None) -> str:
    """The calling process in the OFFLINE sandbox, or with `unit`, the unit layer's, which every process it starts inherits
    and none can leave, so a connection a test, or any child of one, makes past loopback is refused by the OS before a
    packet leaves, and the machine's Claude Code policy is nowhere it looks; and how it is held. The unit layer's is
    refused more: a process started, a socket bound or connected anywhere, another process read, a fetched weight read.
    It is macOS's sandbox_init, the call sandbox-exec makes, on the run's own process, as Bazel's macOS sandbox holds a
    test with the network denied.

    [LAW:single-enforcer] what is proven is what the profile promises, a connection past loopback refused, loopback
    open and no policy found (the unit layer's: loopback closed, a process start, each read of another process and each
    weights folder refused, the process's own record still read), not
    that this call applied it: a run started inside a held one, as wake-training's test of its own conftest starts one,
    is held by its parent's sandbox, and macOS 15 refuses a second sandbox_init in a process held already.
    [LAW:no-silent-failure] a run that is not so held stops before any test, with the OS's reason, whether the run was in
    a sandbox already, sandbox-exec's or Claude Code's sandboxed Bash among them, and which part of the promise failed."""
    # A folder the sandbox refuses answers as absent to a look afterwards, and one that is not there holds no weight to refuse.
    roots = () if unit is None else tuple(root.resolve() for root in unit.weights if root.exists())
    profile = (
        OFFLINE.read_text()
        if unit is None
        else OFFLINE.read_text()
        + UNIT.read_text()
        + "".join(f'(deny file-read* (subpath "{_quoted(root)}"))\n' for root in roots)
    )
    held = f"{OFFLINE}" if unit is None else f"{OFFLINE} and {UNIT}"
    sandbox = ctypes.CDLL("/usr/lib/libsandbox.1.dylib")
    sandbox.sandbox_init.argtypes = [ctypes.c_char_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_char_p)]
    sandbox.sandbox_check.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    error = ctypes.c_char_p()
    # Found before the hold, which refuses the read that finds it.
    outside = None if unit is None else _outside()
    sandbox.sandbox_init(profile.encode(), 0, ctypes.byref(error))
    refused, looped, found = _refused(), _looped(), policy_found()
    forked, unread, scanned = (True, True, []) if outside is None else (_forked(), _unread(roots), _scanned(outside))
    kept = refused and not found and (looped if unit is None else not looped and forked and unread and not scanned)
    if not kept:
        in_one = bool(sandbox.sandbox_check(os.getpid(), None, 0))
        more = (
            ""
            if unit is None
            else f"; a process start refused: {forked}; weights unread: {unread}; process reads and signals not held as the unit layer holds them: {scanned}"
        )
        raise pytest.UsageError(
            f"the run cannot hold itself to {held}: {error.value!r}; in a sandbox already: {in_one}; past loopback refused: {refused}; loopback open: {looped}; Claude Code policy found: {found}{more}"
        )
    return (
        held
        if error.value is None
        else f"{held}, by the sandbox the run started in: sandbox_init said {error.value.decode()!r}"
    )


def _quoted(path: Path) -> str:
    """`path` as a sandbox profile's string holds it."""
    return str(path).replace("\\", "\\\\").replace('"', '\\"')


def _forked() -> bool:
    """Whether the OS refuses this process a child."""
    try:
        subprocess.run(["/usr/bin/true"], check=False)
    except PermissionError:
        return True
    return False


# The kernel's answers about a process: sysctl's CTL_KERN names, and libproc's PROC_PIDTBSDINFO with its record's size.
_KERN_PROC_ALL, _KERN_PROC_PID, _KERN_PROCARGS2 = (1, 14, 0), (1, 14, 1), (1, 49)
_PROC_PIDTBSDINFO, _BSDINFO_SIZE = 3, 136
# struct proc_bsdinfo's pbi_ppid, after its flags, status, exit status and pid.
_BSDINFO_PPID_AT = 16
# What a read the unit layer refuses gets, and what one it lets through does.
_REFUSED, _ANSWERED = errno.errorcode[errno.EPERM], "answered"


def _outside() -> int:
    """A process outside the run's process group, which the sandbox lets the run signal: the run's parent, where the run
    leads its group; otherwise the parent of the process that does, as uv leads the one `uv run` starts the run in."""
    leader = os.getpgrp()
    if leader == os.getpid():
        return os.getppid()
    libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    record = ctypes.create_string_buffer(_BSDINFO_SIZE)
    if libproc.proc_pidinfo(leader, _PROC_PIDTBSDINFO, 0, record, _BSDINFO_SIZE) != _BSDINFO_SIZE:
        raise OSError(
            ctypes.get_errno(), f"the parent of pid {leader}, which leads the run's process group, could not be read"
        )
    return int.from_bytes(record.raw[_BSDINFO_PPID_AT : _BSDINFO_PPID_AT + 4], "little")


def _scanned(outside: int) -> list[str]:
    """Each read or signal of a process that did not get what the unit layer holds it to, with what it got: of another
    process, the run's parent, the process table, its record (its start among it), what it was started as, the list of
    pids, and libproc's word on it, each refused with EPERM, as a signal to `outside` is; of this process, its own record,
    libproc's word on it, and a signal to it, each answered. [LAW:no-silent-failure] a read that failed otherwise, as one into too small a buffer would, is no refusal:
    each sysctl asks only for the size of its answer, which needs no buffer."""
    libc = ctypes.CDLL(None, use_errno=True)
    libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)

    def got(answered: bool) -> str:
        return _ANSWERED if answered else errno.errorcode.get(ctypes.get_errno(), f"errno {ctypes.get_errno()}")

    def sysctl(*mib: int) -> str:
        return got(
            libc.sysctl((ctypes.c_int * len(mib))(*mib), len(mib), None, ctypes.byref(ctypes.c_size_t(0)), None, 0) == 0
        )

    def pidinfo(pid: int) -> str:
        return got(
            libproc.proc_pidinfo(pid, _PROC_PIDTBSDINFO, 0, ctypes.create_string_buffer(_BSDINFO_SIZE), _BSDINFO_SIZE)
            > 0
        )

    def kill(pid: int) -> str:
        # Signal 0, which is checked as any signal is and delivers none.
        try:
            os.kill(pid, 0)
        except OSError as error:
            return errno.errorcode.get(error.errno or 0, f"errno {error.errno}")
        return _ANSWERED

    parent, own = os.getppid(), os.getpid()
    held = {
        "kern.proc.all": (sysctl(*_KERN_PROC_ALL), _REFUSED),
        f"kern.proc.pid.{parent}": (sysctl(*_KERN_PROC_PID, parent), _REFUSED),
        f"kern.procargs2.{parent}": (sysctl(*_KERN_PROCARGS2, parent), _REFUSED),
        "proc_listallpids": (got(libproc.proc_listallpids(None, 0) > 0), _REFUSED),
        f"proc_pidinfo of {parent}": (pidinfo(parent), _REFUSED),
        f"kill of {outside}": (kill(outside), _REFUSED),
        f"kern.proc.pid.{own}": (sysctl(*_KERN_PROC_PID, own), _ANSWERED),
        f"proc_pidinfo of {own}": (pidinfo(own), _ANSWERED),
        f"kill of {own}": (kill(own), _ANSWERED),
    }
    return [f"{read} {said}" for read, (said, holds) in held.items() if said != holds]


def _unread(roots: tuple[Path, ...]) -> bool:
    """Whether the OS refuses this process a look at each of `roots`."""
    for root in roots:
        try:
            os.stat(root)
        except PermissionError:
            continue
        return False
    return True


def policy_found() -> list[str]:
    """Each place the machine's Claude Code policy lives that does not answer this process "no such file", every account's
    plist among them, as the profile hides every account's. A refused read, as a sandbox the run started in may answer, is
    found: the policy is unread here but not in every Claude Code that asks. os.walk lists a plist the profile hides, so
    the look is what keeps it out of the answer, and each folder it cannot list gets the same look, so a refused one is
    found and a missing MANAGED_PREFERENCES is not. These are os.walk and open because they answer alike on every Python
    the project allows, where 3.13's glob and 3.14's exists() hide a refused read."""
    unlisted: list[OSError] = []
    listed = [
        Path(folder, POLICY_PLIST)
        for folder, _, files in os.walk(MANAGED_PREFERENCES, onerror=unlisted.append)
        if POLICY_PLIST in files
    ]
    places = [POLICY_FOLDER, *listed, *(Path(failed.filename) for failed in unlisted)]
    return sorted(str(path) for path in places if not _absent(path))


def _absent(path: Path) -> bool:
    """Whether a read of `path` answers "no such file", as on a machine that has no policy. A folder that is there
    answers that it is a folder."""
    try:
        path.open().close()
    except OSError as failed:
        return failed.errno == errno.ENOENT
    return False


def _refused() -> bool:
    """Whether the OS refuses this process a connection past loopback."""
    try:
        socket.create_connection(UNROUTED, timeout=1).close()
    except OSError as failed:
        return failed.errno == errno.EPERM
    return False


def _looped() -> bool:
    """Whether this process can listen on loopback and connect to what listens there."""
    try:
        with socket.create_server(("127.0.0.1", 0)) as server:
            socket.create_connection(server.getsockname(), timeout=1).close()
    except OSError:
        return False
    return True
