"""The pipeline input on either hub: floor changes and captured audio consumed in capture order."""

import asyncio
from collections.abc import Awaitable, Coroutine
from contextlib import aclosing
from typing import Protocol, override

from pipecat.frames.frames import CancelFrame, EndFrame, EndWorkerFrame, Frame, StartFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_transport import TransportParams

from hands.voice.floorcontrol import FloorControl
from hands.voice.processortask import task_of


class _SendsFrames(Protocol):
    def push_frame(self, frame: Frame, direction: FrameDirection = ...) -> Awaitable[None]: ...
    def push_error(
        self, error_msg: str, *, exception: Exception, force_treat_as_permanent: bool
    ) -> Awaitable[None]: ...


async def end_input(processor: _SendsFrames, stopped: str, error: Exception) -> None:
    await processor.push_error(stopped, exception=error, force_treat_as_permanent=True)
    await processor.push_frame(EndWorkerFrame(reason=stopped), FrameDirection.UPSTREAM)


async def _forward(floor: FloorControl, into: _SendsFrames, stopped: str) -> None:
    try:
        async with aclosing(floor.frames()) as frames:
            async for frame in frames:
                await into.push_frame(frame)
    except Exception as error:
        await end_input(into, stopped, error)


class GateInput(BaseInputTransport):
    def __init__(self, params: TransportParams, floor: FloorControl, stopped: str) -> None:
        super().__init__(params)
        if params.audio_in_filter is not None or not params.audio_in_passthrough:
            raise ValueError("the gated microphone forwards the gate's stream unfiltered, and always passes it through")
        self._floor_control = floor
        self._stopped = stopped
        self._forwarding: asyncio.Task[None] | None = None

    @override
    async def start(self, frame: StartFrame) -> None:
        await super().start(frame)
        self._start_source()
        self._forwarding = task_of(self, self._forward(), "the pipeline's input")

    def _start_source(self) -> None:
        """A local input begins capturing here. Network input arrives through the floor."""

    def _forward(self) -> Coroutine[object, object, None]:
        return _forward(self._floor_control, self, self._stopped)

    def _stop_forwarding(self) -> Awaitable[None]:
        async def stop() -> None:
            if self._forwarding is not None:
                await self.cancel_task(self._forwarding)
                self._forwarding = None
            # Cancellation can happen before the forwarding task opens its iterator.
            self._floor_control.close_frames()

        return stop()

    @override
    async def stop(self, frame: EndFrame) -> None:
        await self._stop_forwarding()
        await super().stop(frame)

    @override
    async def cancel(self, frame: CancelFrame) -> None:
        await self._stop_forwarding()
        await super().cancel(frame)

    @override
    async def cleanup(self) -> None:
        await self._stop_forwarding()
        await super().cleanup()
