"""The connected Mac's microphone and speaker, with a device-drained playback receipt."""

import asyncio
import queue
from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, contextmanager
from typing import Protocol, cast

import pyaudio  # pyrefly: ignore[untyped-import]  # PortAudio calls are typed by Hardware and Stream.

from hands.clock import Clock
from hands.threads import tell
from hands.voice.clips import RATE


class Samples(Protocol):
    def __len__(self) -> int: ...
    def __getitem__(self, segment: slice, /) -> bytes: ...


class Playable(Protocol):
    """Client playback owns immutable bytes. Setup reads a recording that Close can clear."""

    @property
    def pcm(self) -> Samples: ...
    @property
    def rate(self) -> int: ...


class Stream(Protocol):
    def close(self) -> None: ...
    def is_active(self) -> bool: ...


class Hardware(Protocol):
    def open(self, **settings: object) -> Stream: ...
    def terminate(self) -> None: ...


class Devices:
    def __init__(
        self,
        clock: Clock,
        hardware: Hardware | None = None,
        *,
        microphone: int | None = None,
        speaker: int | None = None,
        active: Callable[[], bool] = lambda: True,
    ) -> None:
        self.active = active
        self.input_index = microphone
        self.output_index = speaker
        self.clock = clock
        self.audio = hardware if hardware is not None else cast(Hardware, pyaudio.PyAudio())

    def microphone(self, capture: Callable[[bytes], None]) -> AbstractContextManager[Callable[[], None]]:
        """The call controller runs on the asyncio loop."""
        loop = asyncio.get_running_loop()

        def deliver(data: bytes) -> None:
            _ = tell(loop, capture, data)

        return self.record(deliver)

    @contextmanager
    def record(self, capture: Callable[[bytes], None]) -> Generator[Callable[[], None]]:
        """Deliver synchronously on the input thread so the receiver controls sample lifetime."""
        last: float | None = None
        fault: str | None = None

        def hear(data: bytes, frames: int, _timing: object, flags: int) -> tuple[None, int]:
            nonlocal last, fault
            if not self.active():
                return None, pyaudio.paAbort
            if flags & pyaudio.paInputOverflow or len(data) != frames * 2:
                fault = "The microphone lost part of the recording."
                return None, pyaudio.paAbort
            last = self.clock.now()
            capture(data)
            return None, pyaudio.paContinue

        stream = self.audio.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=RATE,
            input=True,
            input_device_index=self.input_index,
            frames_per_buffer=RATE // 50,
            stream_callback=hear,
        )

        opened = self.clock.now()

        def healthy() -> None:
            if fault or not stream.is_active() or self.clock.now() - (opened if last is None else last) > 1.0:
                raise RuntimeError(fault or "The microphone stopped delivering audio.")

        try:
            yield healthy
        finally:
            stream.close()

    async def play(self, audio: Playable) -> float:
        size = len(audio.pcm)
        offset = 0
        failed = False

        def take(_data: bytes | None, frames: int, _timing: object, flags: int) -> tuple[bytes, int]:
            nonlocal offset, failed
            # [LAW:single-enforcer] The last point before samples cross the device boundary.
            if not self.active():
                failed = True
                return b"", pyaudio.paAbort
            failed |= bool(flags & pyaudio.paOutputUnderflow)
            chunk = audio.pcm[offset : offset + 2 * frames]
            offset += len(chunk)
            return chunk, pyaudio.paComplete if offset == size else pyaudio.paContinue

        if not size:
            return 0.0
        stream = self.audio.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=audio.rate,
            output=True,
            output_device_index=self.output_index,
            stream_callback=take,
        )
        try:
            # PortAudio becomes inactive after the final callback's buffer has finished playing.
            deadline = self.clock.now() + size / (2 * audio.rate) + 1.0
            while stream.is_active():
                if not self.active() or self.clock.now() >= deadline:
                    return 0.0
                await self.clock.sleep(0.01)
            return offset / (2 * audio.rate) if offset == size and not failed else 0.0
        finally:
            # Closing an active PortAudio stream discards pending output on interruption or call loss.
            stream.close()

    @contextmanager
    def downlink(self, rate: int) -> Generator[Callable[[bytes], None]]:
        packets: queue.Queue[bytes] = queue.Queue(maxsize=50)
        remaining = bytearray()

        def pull(_data: bytes | None, frames: int, _timing: object, _flags: int) -> tuple[bytes, int]:
            wanted = 2 * frames
            while len(remaining) < wanted:
                try:
                    remaining.extend(packets.get_nowait())
                except queue.Empty:
                    break
            out = bytes(remaining[:wanted])
            del remaining[:wanted]
            return out.ljust(wanted, b"\0"), pyaudio.paContinue

        stream = self.audio.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=rate,
            output=True,
            frames_per_buffer=rate // 50,
            stream_callback=pull,
        )
        try:
            yield packets.put_nowait
        finally:
            stream.close()

    def close(self) -> None:
        self.audio.terminate()
