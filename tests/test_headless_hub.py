"""Hub behavior available to remote clients on a machine with no desk."""

from collections.abc import Awaitable
from typing import Protocol

from recordinglines import Recorder

from hands.core.place import ClientCall, ReplyTo
from hands.sessions.audit import Announced, Entry
from hands.virtualclock import VirtualClock
from hands.voice.player import LineFrame
from hands.voice.system import Alarm, Post, SystemChannel, SystemFact, TranscriptionFailed


class Channel(Protocol):
    def say(self, fact: SystemFact, reply_to: ReplyTo | None = None, turn_id: str | None = None) -> Awaitable[None]: ...
    def sound(self, alarm: Alarm) -> Awaitable[None]: ...


async def test_a_hub_without_a_desk_speaks_a_fault_only_to_the_call_that_asked() -> None:
    tts = Recorder()
    recorded: list[Entry] = []

    def without_desk() -> Channel:
        return SystemChannel(tts, tts, None, recorded.append, VirtualClock())

    channel = without_desk()
    await channel.say(TranscriptionFailed())
    await channel.sound(Post("no voice"))
    assert not tts.frames
    assert not recorded

    call = ClientCall("browser", "first")
    await channel.say(TranscriptionFailed(), call, "turn-one")
    assert len(tts.frames) == 1
    line = tts.frames[0]
    assert isinstance(line, LineFrame)
    assert (line.reply_to, line.turn_id) == (call, "turn-one")
    assert recorded == [Announced("Speech recognition failed for that turn.", "speech")]
