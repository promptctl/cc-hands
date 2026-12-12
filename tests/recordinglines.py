from asyncio import sleep
from typing import override

from pipecat.frames.frames import Frame
from pipecat.processors.frame_processor import FrameDirection

from hands.voice.player import Lines, Player


class Recorder(Lines):
    """The TTS service and the lines ahead of it at once: what is queued on it, and whether it is usable."""

    def __init__(self) -> None:
        super().__init__(Player(lambda _: None))
        self.frames: list[Frame] = []

    @override
    async def queue_frame(
        self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM, callback: object = None
    ) -> None:
        await sleep(0)
        self.frames.append(frame)
