"""Typed entry points exported by the app's Mach-O launcher for AppKit, TCC and Keychain."""

import ctypes
from collections.abc import Callable
from typing import Protocol, cast

from hands.client.pairing import Pairing

type Action = Callable[[bytes, bytes], None]
_Callback = ctypes.CFUNCTYPE(None, ctypes.c_char_p, ctypes.c_char_p)


class Read(Protocol):
    def __call__(self, buffer: object, size: int, /) -> int: ...


class Native:
    def __init__(self) -> None:
        app = ctypes.CDLL(None)
        fn = app.HandsReadPairing
        fn.argtypes = (ctypes.c_char_p, ctypes.c_size_t)
        fn.restype = ctypes.c_int
        self._read = cast(Read, fn)
        self._save = cast(Callable[[bytes], int], app.HandsSavePairing)
        self._mic = cast(Callable[[], int], app.HandsMicStatus)
        app.HandsAskMic.restype = None
        self.ask_microphone = cast(Callable[[], None], app.HandsAskMic)
        app.HandsStatus.restype = None
        self._status = cast(Callable[[bytes], None], app.HandsStatus)
        app.HandsFinish.restype = None
        self.finish = cast(Callable[[], None], app.HandsFinish)
        app.HandsRunMenu.restype = None
        self._menu = cast(Callable[[object], None], app.HandsRunMenu)
        app.HandsDevice.restype = ctypes.c_char_p
        self._device = cast(Callable[[], bytes], app.HandsDevice)
        app.HandsBundleID.restype = ctypes.c_char_p
        self.identifier = cast(Callable[[], bytes], app.HandsBundleID)
        app.HandsBundlePath.restype = ctypes.c_char_p
        self.path = cast(Callable[[], bytes], app.HandsBundlePath)

    def device(self) -> str:
        return self._device().decode()

    def status(self, message: str) -> None:
        self._status(message.encode())

    def run(self, callback: Action) -> None:
        self._menu(_Callback(callback))

    def pairing(self) -> Pairing | None:
        buffer = ctypes.create_string_buffer(8192)
        status = self._read(buffer, len(buffer))
        if status == -25300:  # errSecItemNotFound
            return None
        if status:
            raise RuntimeError(f"Keychain could not read the paired hub (OSStatus {status}).")
        return Pairing.read(bytes(buffer).split(b"\0", 1)[0].decode())

    def save(self, pair: Pairing) -> None:
        status = self._save(f"{pair.origin}/#{pair.token}".encode())
        if status:
            raise RuntimeError(f"Keychain could not save the paired hub (OSStatus {status}).")

    def microphone(self) -> str:
        return ("undetermined", "restricted", "denied", "authorized")[self._mic()]
