"""Linux file notifications used by the spool and brain lifeline."""

import asyncio
import ctypes
import os
import struct
from pathlib import Path
from typing import Protocol, cast

# linux/inotify.h. Watch directory entries changing and completed or in-progress writes.
_MODIFY = 0x00000002
_CLOSE_WRITE = 0x00000008
_MOVED_FROM = 0x00000040
_MOVED_TO = 0x00000080
_CREATE = 0x00000100
_DELETE = 0x00000200
_DELETE_SELF = 0x00000400
_MOVE_SELF = 0x00000800
_UNMOUNT = 0x00002000
_IGNORED = 0x00008000
_HEADER = struct.Struct("=iIII")


def _checked(result: int) -> int:
    if result < 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    return result


class Watch:
    def __init__(self, path: Path) -> None:
        libc = ctypes.CDLL(None, use_errno=True)
        initialize = libc.inotify_init1
        initialize.argtypes = [ctypes.c_int]
        initialize.restype = ctypes.c_int
        add = libc.inotify_add_watch
        add.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32]
        add.restype = ctypes.c_int
        self.fd = _checked(cast(int, initialize(os.O_NONBLOCK | os.O_CLOEXEC)))
        try:
            mask = _MODIFY | _CLOSE_WRITE | _MOVED_FROM | _MOVED_TO | _CREATE | _DELETE | _DELETE_SELF | _MOVE_SELF
            _ = _checked(cast(int, add(self.fd, os.fsencode(path), mask)))
        except BaseException:
            os.close(self.fd)
            raise

    def removed(self) -> bool:
        """Consume pending notifications. The caller rescans even when the kernel queue overflowed."""
        data = os.read(self.fd, 65536)
        offset = 0
        gone = False
        while offset < len(data):
            _, mask, _, name_size = cast(tuple[int, int, int, int], _HEADER.unpack_from(data, offset))
            gone |= bool(mask & (_DELETE_SELF | _MOVE_SELF | _UNMOUNT | _IGNORED))
            offset += _HEADER.size + name_size
        return gone

    def close(self) -> None:
        os.close(self.fd)


class _Fails(Protocol):
    def set_exception(self, exception: BaseException, /) -> None: ...


def written_to(path: Path) -> asyncio.Future[None]:
    """Arm before checking bytes so a lifeline that writes during setup is heard."""
    loop = asyncio.get_running_loop()
    watch = Watch(path)
    word: asyncio.Future[None] = loop.create_future()

    def check() -> None:
        if path.stat().st_size:
            word.set_result(None)

    def readable() -> None:
        if word.done():
            return
        try:
            if watch.removed():
                raise FileNotFoundError(f"the watched file disappeared: {path}")
            check()
        except OSError as error:
            failed: _Fails = word
            failed.set_exception(error)

    def release(_done: asyncio.Future[None]) -> None:
        _ = loop.remove_reader(watch.fd)
        watch.close()

    try:
        loop.add_reader(watch.fd, readable)
        check()
    except BaseException:
        release(word)
        raise
    word.add_done_callback(release)
    return word
