"""A streaming LocalVQE room, loaded only for local audio. PCM16 at the desk's 16 kHz."""

import ctypes
import os
import weakref
from array import array
from collections.abc import Callable
from pathlib import Path
from typing import cast

from hands.voice.clips import SLOT

_BIN = Path(__file__).resolve().parents[1] / "bin"
_lib = ctypes.CDLL(str(_BIN / "liblocalvqe.dylib"))
_lib.localvqe_new.argtypes = (ctypes.c_char_p,)
_lib.localvqe_new.restype = ctypes.c_void_p
_new = cast(Callable[[bytes], int | None], _lib.localvqe_new)
_lib.localvqe_free.argtypes = (ctypes.c_void_p,)
_lib.localvqe_free.restype = None
_free = cast(Callable[[int], None], _lib.localvqe_free)
_lib.localvqe_reset.argtypes = (ctypes.c_void_p,)
_lib.localvqe_reset.restype = None
_reset = cast(Callable[[int], None], _lib.localvqe_reset)
_lib.localvqe_set_noise_gate.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_float)
_floor = cast(Callable[[int, int, float], int], _lib.localvqe_set_noise_gate)
_lib.localvqe_process_frame_s16.argtypes = (
    ctypes.c_void_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_int,
    ctypes.c_void_p,
)
_process = cast(Callable[[int, bytes, bytes, int, object], int], _lib.localvqe_process_frame_s16)

_HOP = 256
_BYTES = 2 * _HOP


class _Filter:
    def __init__(self, weights: str) -> None:
        model = _BIN / weights
        handle = _new(os.fsencode(model))
        if handle is None:
            raise RuntimeError(f"LocalVQE could not load {model}")
        self.handle = handle
        self._release = weakref.finalize(self, _free, handle)
        self._hop = ctypes.create_string_buffer(_BYTES)

    def process(self, mic: bytes, speaker: bytes) -> bytes:
        status = _process(self.handle, mic, speaker, _HOP, self._hop)
        if status:
            raise RuntimeError(f"LocalVQE failed to process a frame ({status})")
        return self._hop.raw


class _HighPass:
    """Remove mic rumble before linear cancellation. 80 Hz Butterworth at 16 kHz."""

    def __init__(self) -> None:
        self._a = self._b = 0.0

    def filter(self, audio: bytes) -> bytes:
        # Second-order section, transposed direct form II. The two state samples
        # continue across callbacks, including the quiet intervals between turns.
        a, b = self._a, self._b
        out = array("h")
        for sample in array("h", audio):
            scaled = 0.9780304792065597 * sample
            value = scaled + a
            a = b - 2 * scaled + 1.9555782403150352 * value
            b = scaled - 0.9565436765112031 * value
            out.append(max(-32768, min(32767, round(value))))
        self._a, self._b = a, b
        return out.tobytes()


class Room:
    """One paired 10 ms in and out. The model works a hop of 16 ms at a time."""

    # One hop of synthesis delay, plus enough to complete a hop on any 10 ms boundary.
    # At 30 ms the output also falls on a whole reference slot.
    delay_slots = 3
    _padding = bytes(2 * (delay_slots * SLOT - _HOP))

    def __init__(self) -> None:
        # First subtract the learned linear return. The joint processor can then
        # remove residual echo with less distortion of a simultaneous voice.
        self._linear = _Filter("adaptive.gguf")
        self._residual = _Filter("localvqe.gguf")
        # The residual processor sees 6 dB gain, so -54 dBFS corresponds to
        # the -60 dBFS input floor. The same setting applies throughout the call.
        if _floor(self._residual.handle, 1, -54.0):
            raise RuntimeError("Could not set the LocalVQE noise floor")
        self._highpass = _HighPass()
        self._mic = self._speaker = b""
        self._output = self._padding

    def reset(self) -> None:
        _reset(self._linear.handle)
        _reset(self._residual.handle)
        self._highpass = _HighPass()
        self._mic = self._speaker = b""
        self._output = self._padding

    def process(self, mic: bytes, speaker: bytes) -> bytes:
        if len(mic) != 2 * SLOT or len(speaker) != 2 * SLOT:
            raise ValueError("Expected a pair of 10 ms mono PCM16 frames")
        self._mic += self._highpass.filter(mic)
        self._speaker += speaker
        if len(self._mic) >= _BYTES:
            near = self._linear.process(self._mic, self._speaker)
            # Give soft onsets 6 dB of gain only after subtracting the echo.
            # Amplifying the raw mic clips loud playback before it can be modelled.
            boosted = array("h", (max(-32768, min(32767, 2 * x)) for x in array("h", near)))
            self._output += self._residual.process(boosted.tobytes(), self._speaker)
            self._mic = self._mic[_BYTES:]
            self._speaker = self._speaker[_BYTES:]
        ready, self._output = self._output[: len(mic)], self._output[len(mic) :]
        return ready
