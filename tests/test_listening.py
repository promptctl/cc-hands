"""tests/listening.py: a clip fed to the pair as the listener feeds it, a buffer per call on the MLX thread, so a test whose
bound fires while the pair decodes leaves at most that buffer's decode behind it (promptctl-testing-px1f.bno)."""

import threading
from dataclasses import dataclass, field
from typing import override

import pytest
from breakoff import BrokenOff, broken_off_in_its_wait
from conftest import Unspoken
from listening import BUFFER, Live
from speech import silence

from hands.voice import mlxthread
from hands.voice.clips import RATE, Samples, decoded
from hands.voice.mlxthread import OnMLX
from hands.voice.streaming import Decoded


@dataclass
class Held(Unspoken):
    """A session that hears no words, counting the buffers it decodes, whose decode of buffer `held` says it got there and
    waits at `gate`."""

    held: int
    reached: threading.Event = field(default_factory=threading.Event)
    gate: threading.Event = field(default_factory=threading.Event)
    buffers: int = 0

    @override
    def decoded(self, on: OnMLX, samples: Samples) -> Decoded:
        # The clip's opening feed is its empty pre-roll; every other feed of it is a buffer.
        if len(samples) == BUFFER:
            self.buffers += 1
        if self.buffers == self.held + 1:
            self.reached.set()
            _ = self.gate.wait()
        return super().decoded(on, samples)


# Where the clip is held: buffer 50 of 100, the second of two seconds, as the takes' tests timed out part way through one.
HELD, BUFFERS = 50, 100


def test_a_clip_whose_wait_is_broken_off_at_a_buffers_decode_has_no_later_buffer_decoded() -> None:
    session = Held(HELD)
    try:
        with broken_off_in_its_wait(session.reached), pytest.raises(BrokenOff):
            _ = Live(session).spoken(decoded(silence(BUFFERS * BUFFER / RATE)))
    finally:
        session.gate.set()
    # Behind the held buffer's decode on the MLX thread, and whatever was given it after.
    mlxthread.call(lambda _: None)
    assert session.buffers == HELD + 1
