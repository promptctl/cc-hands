"""Bytes one run of hands hands the run it execs into: POSIX shared memory with no name, named to the run after by a
descriptor the exec keeps open. Memory, never a file: the brain's login crosses in it."""

# [LAW:one-source-of-truth] CPython's own binding of shm_open and shm_unlink, the one multiprocessing.shared_memory wraps.
# That wrapper is not used: it keeps its descriptor to itself, and registers each object with a resource tracker, a
# process of its own that unlinks on its own schedule.
import _posixshmem
import fcntl
import mmap
import os
import struct
from dataclasses import dataclass
from typing import cast

from hands.clock import Clock

# The lowest descriptor shared memory crosses an exec by. Below it are stdin, stdout and stderr: reading a handover closes
# its descriptor, which must never be one of those.
FIRST = 3
# The count of the bytes an object holds, written before them: its size is a whole number of pages, more than it holds.
_HELD = struct.Struct(">Q")


@dataclass(frozen=True)
class Descriptor:
    """[LAW:single-enforcer] the descriptor shared memory crosses an exec by, as both ends hold it: never below FIRST,
    which `write` makes it above and `parsed` refuses."""

    number: int


def parsed(text: str) -> Descriptor:
    """[LAW:parse-dont-validate] the descriptor `text` names, as `write` made one; ValueError for one that is no number or
    is one of stdio's."""
    try:
        number = int(text)
    except ValueError as error:
        raise ValueError(f"{text!r} is not a file descriptor") from error
    if number < FIRST:
        raise ValueError(f"{text!r} is no descriptor shared memory crosses an exec by: those below {FIRST} are stdio's")
    return Descriptor(number)


def write(clock: Clock, data: bytes) -> Descriptor:
    """A descriptor of shared memory holding `data`, which no child inherits and an exec that keeps it keeps open. Its
    name, random on `clock`, is unlinked as it is made, so nothing outlives its last descriptor, a crash's included."""
    name = f"/hands-{clock.token(8)}"
    made = _posixshmem.shm_open(name, os.O_CREAT | os.O_EXCL | os.O_RDWR, mode=0o600)
    try:
        _posixshmem.shm_unlink(name)
        os.ftruncate(made, _HELD.size + len(data))
        with mmap.mmap(made, _HELD.size + len(data)) as memory:
            _HELD.pack_into(memory, 0, len(data))
            memory[_HELD.size :] = data
        # A copy at FIRST or above: a run whose stdio was closed is given 0, 1 or 2 by shm_open, which the run after
        # refuses. Close-on-exec, as shm_open's own is: the exec that keeps it marks it inheritable (`starting.execv`).
        return Descriptor(fcntl.fcntl(made, fcntl.F_DUPFD_CLOEXEC, FIRST))
    finally:
        os.close(made)


def read(descriptor: Descriptor) -> bytes:
    """What `write` put in the shared memory `descriptor` names, which is closed however the read went. OSError where it
    names nothing that can be mapped; ValueError where what it holds is not laid out as `write` lays it out."""
    try:
        with mmap.mmap(descriptor.number, os.fstat(descriptor.number).st_size, prot=mmap.PROT_READ) as memory:
            if len(memory) < _HELD.size:
                raise ValueError(f"it holds {len(memory)} bytes, fewer than the count of what it holds takes")
            (held,) = cast(tuple[int], _HELD.unpack_from(memory))
            if _HELD.size + held > len(memory):
                raise ValueError(f"it says it holds {held} bytes, more than its {len(memory) - _HELD.size}")
            return memory[_HELD.size : _HELD.size + held]
    finally:
        os.close(descriptor.number)
