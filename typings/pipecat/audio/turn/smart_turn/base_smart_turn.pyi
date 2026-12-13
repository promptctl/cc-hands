"""The subset of Pipecat's Smart Turn analyzer base used by Hands."""

from abc import abstractmethod
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import numpy.typing as npt
from pipecat.audio.turn.base_turn_analyzer import BaseTurnAnalyzer, BaseTurnParams, EndOfTurnState
from pipecat.metrics.metrics import MetricsData, TurnMetricsData

class SmartTurnParams(BaseTurnParams):
    stop_secs: float
    pre_speech_ms: float
    max_duration_secs: float

class BaseSmartTurn(BaseTurnAnalyzer):
    # The audio appended since the last buffer appended as speech, in milliseconds.
    _silence_ms: float
    # The buffers appended that it still keeps: the time each was appended, and its samples.
    _audio_buffer: list[tuple[float, npt.NDArray[np.int16]]]

    def __init__(self, *, sample_rate: int | None = None, params: SmartTurnParams | None = None) -> None: ...
    @property
    def speech_triggered(self) -> bool: ...
    @property
    def params(self) -> SmartTurnParams: ...
    def append_audio(self, buffer: bytes, is_speech: bool) -> EndOfTurnState: ...
    async def analyze_end_of_turn(self) -> tuple[EndOfTurnState, MetricsData | None]: ...
    def update_vad_start_secs(self, vad_start_secs: float) -> None: ...
    def clear(self) -> None: ...
    async def cleanup(self) -> None: ...
    @property
    def _model_executor(self) -> ThreadPoolExecutor: ...
    # The segment step builds only TurnMetricsData, and none for a segment with no audio in it.
    def _process_speech_segment(
        self, audio_buffer: list[tuple[float, npt.NDArray[np.int16]]]
    ) -> tuple[EndOfTurnState, TurnMetricsData | None]: ...
    @abstractmethod
    def _predict_endpoint(self, audio_array: npt.NDArray[np.float32]) -> dict[str, object]: ...
