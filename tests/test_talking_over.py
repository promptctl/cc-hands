"""Talking over hands: a clip conversation mode opens, where the desk's own detector opens it and with what the clip
owner kept from before it, cuts hands off on the first words the streaming recognizer hears in it, at the same place in
the audio on every machine; a cough and the keyboard cut nothing off.

Every part is production's, on recorded audio: the desk's driver with Silero and Smart Turn, the push-to-talk gate it
moves, the clip owner the gate's frames are cut into clips by, and the real pair hearing them, which holds this module's
pair (conftest's `Pairs`). "Sooner than Whisper" is measured on the ticket, in wall-clock time, not here: master no
longer has Whisper's overhearing."""

import asyncio
import time
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, override

import numpy as np
import pipecat.audio.turn.smart_turn.base_smart_turn as base_smart_turn
import pipecat.audio.vad.silero as silero
import pytest
import pytest_asyncio
from caches import PAIR, SMART_TURN
from conftest import PAIRS, consuming, events, hearing_with, running
from pipecat.audio.vad.vad_analyzer import VADState
from pipecat.frames.frames import Frame, InputAudioRawFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from test_streaming import NOT_SPEECH, READER, fixture_clips, hearings, pcm

from hands.clock import SYSTEM
from hands.fanout import Fanout
from hands.sessions.audit import Entry
from hands.voice import deskdriver, streaming
from hands.voice.clipowner import ClipOwner
from hands.voice.clips import RATE, Clip, Fate, Hearings, Sound
from hands.voice.desk import FollowUpWindowOpened, Made, ModeChanged, Served, Woken
from hands.voice.floorcontrol import FloorControl, Move
from hands.voice.handsvoice import HandsVoice, RoomAudio
from hands.voice.listening import ListeningModes
from hands.voice.pushtotalk import KeyEvent
from hands.voice.turnlife import TurnDetector, Verdict
from hands.voice.turnstop import SpeechHeard

pytestmark = [pytest.mark.outside, pytest.mark.loads(PAIR, SMART_TURN)]

FRAME = 320

# The first four utterances of the reader, then a cough, then the keyboard, each after 4 s of exact zeros, and 4 s after
# the last: longer than Smart Turn's stop_secs (3 s), so the desk ends every clip before the next sound, whatever Smart
# Turn judges.
SOUNDS = [*fixture_clips(READER)[:4], *NOT_SPEECH]
GAP = np.zeros(4 * RATE, np.float32)
TIMELINE = np.concatenate([*(part for sound in SOUNDS for part in (GAP, sound)), GAP])
# The frames the desk hears it in, the last one short.
FRAMES = -(-len(TIMELINE) // FRAME)
# Where each sound's first sample is on the timeline.
FIRST = [len(GAP) * (n + 1) + sum(map(len, SOUNDS[:n])) for n in range(len(SOUNDS))]
FIRST_NOT_SPEECH = FIRST[4]


class Heard:
    """The clock Silero and Smart Turn read, as the `time` module, set to how much audio the desk has heard.

    [LAW:no-ambient-temporal-coupling] both read the wall clock as if audio came at real-time pace: Silero resets its
    state every 5 s of it, and Smart Turn keeps the speech it judges by it. Here a frame takes as long as the run spends
    on it, so on the wall clock the resets would fall at other places in the audio on another machine, and the segments
    judged differ from a live turn's."""

    def __init__(self) -> None:
        self.seconds = 0.0

    def time(self) -> float:
        return self.seconds

    def monotonic(self) -> float:
        return self.seconds

    def __getattr__(self, name: str) -> Any:
        # Everything else is the wall clock's: Smart Turn times its own inference by `perf_counter`.
        return getattr(time, name)


@dataclass
class Counted:
    """The recognizer, as the clip owner's listener, counting the hearings it returns and the sample of the timeline each
    was returned at: the owner runs them on one lane, in that order, so the k-th `hearing` event is the k-th returned."""

    recognizer: streaming.StreamingRecognizer
    captured: Callable[[], int]
    returned: list[int] = field(default_factory=list[int])
    name: str = streaming.StreamingRecognizer.name

    def opened(self, clip: Clip, before: Sound) -> Hearings:
        return self._counted(self.recognizer.opened(clip, before))

    def heard(self, sound: Sound) -> Hearings:
        return self._counted(self.recognizer.heard(sound))

    def ended(self, clip: Clip, fate: Fate, sound: Sound) -> Hearings:
        return self._counted(self.recognizer.ended(clip, fate, sound))

    def _counted(self, hearings: Hearings) -> Hearings:
        self.returned += [self.captured()] * len(hearings)
        return hearings


class Recorded:
    """Every entry the run records, from whichever thread records it, each one waking what waits on them.

    [LAW:single-enforcer] a wait that never ends, loading or decoding on the recognizer's thread, which moves nothing
    the loop can see until it does, is ended by the suite's timeout."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self.entries: list[Entry] = []
        self._loop = loop
        self._added = asyncio.Event()

    def __call__(self, entry: Entry) -> None:
        self.entries.append(entry)
        self._loop.call_soon_threadsafe(self._added.set)

    async def until(self, done: Callable[[], bool]) -> None:
        """Once `done` holds of what has been recorded."""
        while not done():
            self._added.clear()
            await self._added.wait()


class Downstream(FrameProcessor):
    """What reaches the frame after the clip owner: how many frames of audio, and how many barge-ins."""

    def __init__(self) -> None:
        super().__init__()  # (untyped in Pipecat)
        self.frames = 0
        self.barge_ins = 0
        self._passed = asyncio.Event()

    async def reached(self, frames: int) -> None:
        """Once `frames` frames of audio have passed, woken by each as it passes."""
        while self.frames < frames:
            self._passed.clear()
            await self._passed.wait()

    @override
    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        match frame:
            case InputAudioRawFrame():
                self.frames += 1
                self._passed.set()
            case SpeechHeard():
                self.barge_ins += 1
            case _:
                pass
        await self.push_frame(frame, direction)


class Unheard:
    """A transcriber that says nothing of any clip: what the barge-in is, not what the clip held, is heard here."""

    async def transcribed(self, clip: Clip, sound: Sound) -> str | None:
        return None


class Microphone:
    """The desk's turn detector, as the microphone hands it each frame: captured first, tagged with the gate as the desk's moves
    left it and into the clip owner, the way the capture thread tags it, then heard by the models.

    [LAW:no-ambient-temporal-coupling] `drive` asks of frame n only once it has stepped every move frame n - 1 made, so
    each frame carries the gate those moves left; and a frame returns only once the owner has passed it on and every
    hearing returned so far has its event, so where a clip's words barge in is the same on every machine."""

    def __init__(self, models: TurnDetector, capture: Callable[[bytes], Any], clock: Heard) -> None:
        self._models = models
        self._capture = capture
        self._clock = clock

    @property
    def pending_samples(self) -> int:
        return self._models.pending_samples

    async def detect(self, audio: bytes) -> VADState:
        await self._capture(audio)
        self._clock.seconds += len(audio) // 2 / RATE
        return await self._models.detect(audio)

    async def finish_detection(self) -> VADState | None:
        return await self._models.finish_detection()

    def heard(self, audio: bytes, speech: bool) -> bool:
        return self._models.heard(audio, speech)

    async def judge(self) -> Verdict:
        return await self._models.judge()

    def clear(self) -> None:
        self._models.clear()

    def reset(self, *, after_wake: bool = False) -> None:
        self._models.reset(after_wake=after_wake)


async def unwoken(audio: bytes, begun: bool) -> Woken | None:
    return None


@asynccontextmanager
async def untapped(into: Callable[[KeyEvent], None]) -> AsyncGenerator[None]:
    yield


def sound_at(sample: int) -> int:
    """Which sound of the timeline a sample is in, or after: the last whose first sample it is at or past."""
    return max(n for n, first in enumerate(FIRST) if first <= sample)


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def recognizing() -> tuple[streaming.StreamingRecognizer, Recorded]:
    """The recognizer, with the real pair loaded on its own thread as a run loads it, and what it recorded on the way: the
    module's work, set up under a bound of its own (tests/timeouts.py). The load is done before the pipeline starts,
    whose start a load holding the loop would hold past its bound on CI's VMs; the first frame then waits for nothing it
    does."""
    record = Recorded(asyncio.get_running_loop())
    recognizer = streaming.StreamingRecognizer(SYSTEM, PAIRS.fetched, record)
    await record.until(lambda: bool(events(record.entries, "streaming.loaded")))
    return recognizer, record


@pytest.mark.asyncio(loop_scope="module")
async def test_talking_over_hands_barges_in_at_the_first_words_heard_and_a_cough_or_the_keys_cut_nothing_off(
    recognizing: tuple[streaming.StreamingRecognizer, Recorded], monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = Heard()
    monkeypatch.setattr(silero, "time", clock)
    monkeypatch.setattr(base_smart_turn, "time", clock)
    recognizer, record = recognizing
    gate = FloorControl(SYSTEM, record)
    captured = 0
    moves: list[tuple[int, Move]] = []
    [load] = events(record.entries, "streaming.loaded")
    assert load.outcome == "ok", load.error
    listener = Counted(recognizer, lambda: captured * FRAME)
    downstream = Downstream()
    async with (
        running([ClipOwner(SYSTEM, Unheard(), (listener,), record), downstream]) as run,
        deskdriver.loaded(SYSTEM, RATE, record, "desk.loaded") as models,
        consuming(gate, run.worker.queue_frame),
    ):

        async def capture(audio: bytes) -> None:
            nonlocal captured
            captured += 1
            # As the desk's capture thread captures a buffer: enqueued behind every gate write the desk's moves made.
            gate.captured("desk", audio, audio, None, RATE, 1)
            # The owner tells its listeners of a frame before it passes it on, so once the frame has passed, every
            # hearing it returned is counted.
            await downstream.reached(captured)
            await record.until(lambda: len(hearings(record.entries)) == len(listener.returned))

        frames = pcm(TIMELINE)
        modes = ListeningModes("off")
        choosing_conversation = asyncio.create_task(modes.choose("conversation", "tool"))

        @asynccontextmanager
        async def overheard() -> AsyncGenerator[AsyncIterator[RoomAudio]]:
            async def buffers() -> AsyncIterator[RoomAudio]:
                # In conversation mode before the first frame is overheard, so the desk hears all of it: the choice is answered once
                # the desk has stepped it.
                await choosing_conversation
                for at in range(0, len(frames), 2 * FRAME):
                    yield RoomAudio(frames[at : at + 2 * FRAME], at / (2 * RATE))
                await asyncio.Event().wait()

            yield buffers()

        async def served(act: Served) -> None:
            match act:
                case Made(move=move, by=by):
                    moves.append((captured, move))
                    match move:
                        case "stop" | "drop" | "timeout" as how:
                            gate.end(gate.gate.turn, how, by)
                        case beginning:
                            gate.move(beginning, by)
                case ModeChanged():
                    pass
                case FollowUpWindowOpened():
                    raise AssertionError(f"an follow-up window opened though hands never spoke: {act}")

        driving = asyncio.create_task(
            deskdriver.drive(
                SYSTEM,
                untapped,
                overheard,
                hearing_with(Microphone(models, capture, clock), unwoken),
                Fanout[HandsVoice]().subscribed,
                modes,
                served,
                record,
            )
        )
        # Heard to its last frame, past the owner, or the drive failed on the way, which is said; then every hearing the
        # owner was given has its event.
        through = asyncio.ensure_future(downstream.reached(FRAMES))
        await asyncio.wait({driving, through}, return_when=asyncio.FIRST_COMPLETED)
        through.cancel()
        assert not driving.done(), driving
        await record.until(lambda: len(hearings(record.entries)) == len(listener.returned))
        # Nothing in the pipeline raised on the way, which a frame that still passed would not show.
        assert run.errors == [], run.errors
        driving.cancel()
        with pytest.raises(asyncio.CancelledError):
            await driving
    heard = hearings(record.entries)
    # Every hearing heard its clip: a failed one says why here, not as a fact it lacks below.
    assert [event.error for event in heard if event.outcome != "ok"] == []
    # Each utterance opens one clip, where the desk's own detector opened it.
    opened = [sound_at(frame * FRAME) for frame, move in moves if move == "start"]
    assert opened[:4] == [0, 1, 2, 3], moves
    # Where each clip's words barged in while it was open, at this sample of the audio, in ms from its utterance's first sample: the
    # first `hearing` of the clip with `barge_in: true`, as the clip owner said it.
    barge_ins: dict[int, int] = {}
    for at, event in zip(listener.returned, heard, strict=True):
        match event.facts:
            case {"barge_in": True, "clip": int() as clip}:
                barge_ins.setdefault(clip, at)
            case _:
                pass
    assert {clip: (at - FIRST[sound_at(at)]) * 1000 // RATE for clip, at in barge_ins.items()} == {
        1: 940,
        2: 810,
        3: 910,
        4: 890,
    }, moves
    # Every barge-in the owner said reached the frame after it.
    assert downstream.barge_ins == sum(bool(event.facts["barge_in"]) for event in heard)
    # No barge-in from the cough's first sample to the timeline's end.
    assert [
        at
        for at, event in zip(listener.returned, heard, strict=True)
        if event.facts["barge_in"] and at >= FIRST_NOT_SPEECH
    ] == []
