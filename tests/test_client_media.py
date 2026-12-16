"""Microphone callbacks on the native Mac client."""

from collections.abc import Callable
from typing import cast

import pytest

from hands.client.media import Devices, Stream
from hands.virtualclock import VirtualClock


async def test_microphone_loss_invalidates_capture_and_releases_stream() -> None:
    for failure in ("stopped", "stalled", "partial"):
        check_input_loss(failure)


def check_input_loss(failure: str) -> None:
    class Input:
        active = True
        closed = False
        callback: Callable[[bytes, int, object, int], tuple[None, int]] | None = None

        def open(self, **settings: object) -> Stream:
            self.callback = cast(Callable[[bytes, int, object, int], tuple[None, int]], settings["stream_callback"])
            return self

        def close(self) -> None:
            self.closed = True

        def is_active(self) -> bool:
            return self.active

        def terminate(self) -> None:
            pass

    clock = VirtualClock()
    hardware = Input()
    recorded: list[bytes] = []
    with Devices(clock, hardware).microphone(recorded.append) as healthy:
        healthy()
        if failure == "stopped":
            hardware.active = False
        elif failure == "stalled":
            clock.advance(2)
        else:
            assert hardware.callback is not None
            _ = hardware.callback(b"", 320, None, 0)
        with pytest.raises(RuntimeError, match="microphone"):
            healthy()
    assert hardware.closed
    assert not recorded
