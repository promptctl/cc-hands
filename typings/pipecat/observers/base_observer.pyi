"""The Pipecat frame-observer interface used by Hands."""

from collections.abc import Awaitable
from dataclasses import dataclass

from pipecat.frames.frames import Frame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.utils.asyncio.task_manager import BaseTaskManager
from pipecat.utils.base_object import BaseObject

@dataclass
class FrameProcessed:
    processor: FrameProcessor
    frame: Frame
    direction: FrameDirection
    timestamp: int

@dataclass
class FramePushed:
    source: FrameProcessor
    destination: FrameProcessor
    frame: Frame
    direction: FrameDirection
    timestamp: int

@dataclass
class ProcessorSetUp:
    processor: FrameProcessor
    started_at_ns: int
    finished_at_ns: int

@dataclass
class StartupWarmup:
    started_at_ns: int
    finished_at_ns: int

class BaseObserver(BaseObject):
    def __init__(self, *, name: str | None = None, task_manager: BaseTaskManager | None = None) -> None: ...
    def on_process_frame(self, data: FrameProcessed) -> Awaitable[None]: ...
    def on_push_frame(self, data: FramePushed) -> Awaitable[None]: ...
    def on_processor_setup(self, data: ProcessorSetUp) -> Awaitable[None]: ...
    def on_startup_warmup(self, data: StartupWarmup) -> Awaitable[None]: ...
    def on_pipeline_started(self) -> Awaitable[None]: ...
