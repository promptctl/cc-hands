"""Something a session gives hands to say unasked is one wide event, from heard to its fate, read off the output
transport by the frames sent with what says it."""

import asyncio
import threading
from collections.abc import AsyncGenerator, Awaitable, Sequence
from dataclasses import dataclass
from typing import Literal, cast, override

import numpy as np
import pytest
from conftest import patiently, running
from pipecat.frames.frames import Frame, InterruptionFrame, OutputAudioRawFrame, TTSAudioRawFrame, TTSSpeakFrame
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.transports import base_output
from pipecat.transports.local.audio import LocalAudioTransportParams
from test_microphone import Device, FreshPortAudio, Room, _phone
from test_synthesis import speech

from hands.clock import SYSTEM, Clock
from hands.core.effects import SessionGone
from hands.core.playback import Own
from hands.core.session import SessionId
from hands.sessions.audit import Entry
from hands.sessions.wide import WideEvent, begun
from hands.virtualclock import VirtualClock
from hands.voice.clips import Synthesis
from hands.voice.devicechoice import DefaultDevices, Hardware
from hands.voice.floorcontrol import FloorControl
from hands.voice.handsvoice import DeskQuiet, HandsStartedSpeaking, HandsStoppedSpeaking
from hands.voice.microphone import GatedAudioTransport, PortAudio, Pull
from hands.voice.synthesis import Ended, Made, SpeakingIn
from hands.voice.utterance import Audible, Resumed, Utterance, Utterances, Uttered, Uttering, uttering

API = SessionId("api")
GONE = SessionGone(API)
# What the output transport pushes of one utterance: the frames that lead and close it, and what plays between.
Step = Literal["lead", "audio", "barge-in", "resume", "close"]
AUDIO = OutputAudioRawFrame(audio=b"\x00\x00" * 160, sample_rate=16_000, num_channels=1)


def synthesized(frames: int) -> list[Frame]:
    """One synthesis of hands' TTS as it reaches the speaker: `frames` frames of 100 ms of sound, led on and made."""
    synthesis = Synthesis("alba", "Hands here.", begun(SYSTEM), line=Own("Hands here."))
    return [
        SpeakingIn(synthesis),
        *(TTSAudioRawFrame(b"\x01\x00" * 1600, 16_000, 1) for _ in range(frames)),
        Made(synthesis, 0.01, frames * 0.1, None),
    ]


@dataclass
class Rig:
    utterances: Utterances
    recorded: list[Entry]
    audible: Audible
    output: FrameProcessor
    # The output transport's clock, which the test moves.
    clock: VirtualClock

    async def played(self, frames: Sequence[Frame]) -> None:
        """Each frame pushed by the output transport, in order, as it plays it."""
        for frame in frames:
            await self.audible.on_push_frame(
                FramePushed(self.output, FrameProcessor(), frame, FrameDirection.DOWNSTREAM, 0)
            )

    async def event(self) -> WideEvent:
        def utterances() -> list[WideEvent]:
            return [entry for entry in self.recorded if isinstance(entry, WideEvent) and entry.event == "utterance"]

        async with asyncio.timeout(5):
            await patiently(lambda: bool(utterances()), lambda: len(self.recorded))
        [event] = utterances()
        return event


@pytest.fixture
async def rig() -> AsyncGenerator[Rig, None]:
    recorded: list[Entry] = []
    utterances = Utterances(SYSTEM, recorded.append)
    output, clock = FrameProcessor(), VirtualClock()
    keeping = asyncio.create_task(utterances.keep())
    try:
        yield Rig(utterances, recorded, Audible(clock, output), output, clock)
    finally:
        keeping.cancel()
        await asyncio.gather(keeping, return_exceptions=True)


def said(utterance: Utterance) -> tuple[Frame, ...]:
    """What the brain's stage sends to say a line as written, with what reads its fate."""
    return uttering((utterance,), (TTSSpeakFrame("The session api is gone."),))


async def test_an_announcement_spoken_is_one_event_with_its_first_audio_timed_from_when_it_was_heard(rig: Rig) -> None:
    utterance = rig.utterances.heard(API, GONE)
    lead, line, close = said(utterance)
    rig.clock.advance(utterance.begun.began + 0.25 - rig.clock.now())
    await rig.played([lead, AUDIO])
    rig.clock.advance(1.0)
    await rig.played([AUDIO, close])
    event = await rig.event()
    assert (
        event.outcome,
        event.facts["fate"],
        event.facts["first_audio_ms"],
        event.facts["session"],
        event.facts["heard"],
    ) == ("ok", "played", 250.0, API, GONE)
    assert [type(frame) for frame in (lead, line, close)] == [Uttering, TTSSpeakFrame, Uttered]


@pytest.mark.parametrize(
    ("steps", "fate"),
    [
        pytest.param(("lead", "close"), "silent", id="handed on and nothing of it played"),
        pytest.param(("lead", "audio", "barge-in", "close"), "barged_in", id="a barge-in over it"),
        pytest.param(("lead", "barge-in", "close"), "barged_in", id="a barge-in before its first audio"),
        pytest.param(("close",), "barged_in", id="a barge-in that dropped it before it reached the speaker"),
        pytest.param(
            ("lead", "audio", "barge-in", "resume", "audio", "close"),
            "played",
            id="a barge-in the turn saying it went on through",
        ),
        pytest.param(
            ("barge-in", "resume", "audio", "close"),
            "played",
            id="a barge-in the turn went on through, that dropped its lead",
        ),
    ],
)
async def test_what_of_an_utterance_was_heard_is_read_off_the_output_transport(
    rig: Rig, steps: Sequence[Step], fate: str
) -> None:
    utterance = rig.utterances.heard(API, GONE)
    lead, _, close = said(utterance)
    pushed: dict[Step, Frame] = {
        "lead": lead,
        "audio": AUDIO,
        "barge-in": InterruptionFrame(),
        "resume": Resumed((utterance,)),
        "close": close,
    }
    await rig.played([pushed[step] for step in steps])
    assert (await rig.event()).facts["fate"] == fate


async def test_audio_that_played_after_a_barge_in_cut_an_utterance_is_not_its_first(rig: Rig) -> None:
    utterance = rig.utterances.heard(API, GONE)
    lead, _, close = said(utterance)
    await rig.played([lead, InterruptionFrame(), AUDIO, close])
    event = await rig.event()
    assert event.facts["fate"] == "barged_in"
    assert "first_audio_ms" not in event.facts


async def test_audio_that_played_before_an_utterance_was_led_on_is_not_its_first(rig: Rig) -> None:
    utterance = rig.utterances.heard(API, GONE)
    lead, _, close = said(utterance)
    await rig.played([AUDIO, Uttered(()), lead, close])
    event = await rig.event()
    assert event.facts["fate"] == "silent"
    assert "first_audio_ms" not in event.facts


async def test_an_utterance_open_as_hands_stops_ends_cancelled() -> None:
    recorded: list[Entry] = []
    utterances = Utterances(SYSTEM, recorded.append)
    keeping = asyncio.create_task(utterances.keep())
    utterances.heard(API, SessionGone(API))
    await asyncio.sleep(0.05)
    keeping.cancel()
    await asyncio.gather(keeping, return_exceptions=True)
    [event] = recorded
    assert isinstance(event, WideEvent)
    assert (event.event, event.outcome, event.facts["session"]) == (
        "utterance",
        "cancelled",
        API,
    )


async def test_an_utterance_failed_on_its_way_says_why_and_its_fate_all_the_same(rig: Rig) -> None:
    utterance = rig.utterances.heard(API, GONE)
    utterance.fail("the text could not be summarised: SummaryFailed: nothing came back")
    utterance.settle("noted")
    event = await rig.event()
    assert (event.outcome, event.error, event.facts["fate"]) == (
        "failed",
        "the text could not be summarised: SummaryFailed: nothing came back",
        "noted",
    )


async def test_an_utterance_settled_twice_is_refused(rig: Rig) -> None:
    utterance = rig.utterances.heard(API, GONE)
    utterance.settle("dropped")
    with pytest.raises(asyncio.InvalidStateError):
        utterance.settle("played")
    assert (await rig.event()).facts["fate"] == "dropped"


class Playing:
    """A speaker device driven as PortAudio drives a callback stream: it takes 20 ms of sound every millisecond, as fast
    as it is given it, unless it is holding."""

    def __init__(self) -> None:
        self.pull: Pull | None = None
        self.holding = False
        self.sounded = 0  # samples taken that were not silence
        self._stopped = threading.Event()

    def start_stream(self) -> None:
        threading.Thread(target=self._play, daemon=True).start()

    def stop_stream(self) -> None:
        self._stopped.set()

    def close(self) -> None: ...

    def _play(self) -> None:
        assert self.pull is not None, "opened before it is started"
        while not self._stopped.wait(0.001):
            if not self.holding:
                timing = {"current_time": 1.0, "output_buffer_dac_time": 1.0}
                taken = self.pull(None, 320, timing, 0)[0]
                self.sounded += int(np.count_nonzero(np.frombuffer(taken, np.int16)))


class Speakers(FreshPortAudio):
    """PortAudio whose speaker is a device that plays."""

    def __init__(self) -> None:
        super().__init__([])
        self.speaker = Playing()

    @override
    def open(self, **settings: object) -> Playing:
        self.speaker.pull = cast(Pull, settings["stream_callback"])
        return self.speaker


async def test_the_output_transport_passes_what_reads_an_utterance_in_order_with_the_audio_it_writes() -> None:
    """The output transport writes audio to the device and passes every other frame on only once the audio ahead of it is
    written: the fate read off its pushes is what the speaker played, with hands' own transport on a fake device."""
    speakers = Speakers()
    params = LocalAudioTransportParams(audio_out_enabled=True, audio_out_sample_rate=16_000)
    speaker = GatedAudioTransport(
        SYSTEM,
        params,
        FloorControl(SYSTEM, lambda _: None),
        _phone(),
        lambda _: None,
        portaudio=lambda: speakers,
        hardware=lambda: Hardware(DefaultDevices(input=1, output=1)),
        make_echo=Room,
    ).output()
    recorded: list[Entry] = []
    utterances = Utterances(SYSTEM, recorded.append)
    keeping = asyncio.create_task(utterances.keep())
    utterance = utterances.heard(API, GONE)
    try:
        async with running([speaker], observers=[Audible(SYSTEM, speaker)]) as run:
            await run.worker.queue_frames([Uttering((utterance,)), *synthesized(1), Uttered((utterance,))])
            async with asyncio.timeout(5):
                await patiently(lambda: bool(recorded), lambda: len(recorded))
    finally:
        keeping.cancel()
        await asyncio.gather(keeping, return_exceptions=True)
    [event] = recorded
    assert isinstance(event, WideEvent)
    assert event.facts["fate"] == "played"
    assert isinstance(event.facts["first_audio_ms"], float)
    assert speakers.speaker.sounded  # the line reached the device


async def test_the_speaker_says_hands_started_speaking_and_once_its_audio_has_played_out_that_it_stopped_speaking_at_the_desk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = VirtualClock()
    device, portaudio = Device(clock), FreshPortAudio([])
    loop = asyncio.get_running_loop()
    sender_wait: asyncio.Future[float | None] = loop.create_future()
    wrote_synthesis: asyncio.Future[None] = loop.create_future()

    def open_device(**settings: object) -> Device:
        return device.open(cast(Pull, settings["stream_callback"]))

    monkeypatch.setattr(portaudio, "open", open_device)

    class SenderAsyncio:
        PriorityQueue = asyncio.PriorityQueue
        Queue = asyncio.Queue
        QueueEmpty = asyncio.QueueEmpty
        Task = asyncio.Task
        sleep = staticmethod(clock.sleep)

        @staticmethod
        async def wait_for[T](ready: Awaitable[T], timeout: float | None) -> T:  # noqa: ASYNC109 - asyncio signature
            if not sender_wait.done():
                sender_wait.set_result(timeout)
            async with clock.timeout(timeout):
                return await ready

    # Keep Pipecat's real sender, including its stop when no TTS stop frame arrives.
    monkeypatch.setattr(base_output, "asyncio", SenderAsyncio)
    speaker = _speaker(portaudio, [], clock=clock).output()

    class Written(BaseObserver):
        @override
        async def on_push_frame(self, data: FramePushed) -> None:
            if data.source is speaker and isinstance(data.frame, Ended) and not wrote_synthesis.done():
                wrote_synthesis.set_result(None)

    async with speaker.spoken() as edges, running([speaker], observers=[Written()]) as run:
        await run.worker.queue_frames(_synthesized(_synthesis("alba", clock), 1, 1280))
        assert await anext(edges) == HandsStartedSpeaking()
        await wrote_synthesis
        fallback = await sender_wait
        assert fallback is not None
        await clock.scheduled(fallback)

        # A single sender chunk takes two device callbacks, each queued 125 ms ahead of its DAC time.
        assert device.take(latency=0.125)[0] == b"\x01\x00" * 320
        clock.advance(0.020)
        assert device.take(latency=0.125)[0] == b"\x01\x00" * 320
        last_sample = 0.020 + 0.125 + 0.020
        await clock.scheduled(last_sample)
        clock.advance_to(last_sample)
        assert await anext(edges) == DeskQuiet(())
        assert speaker.hands_speaking

        clock.advance_to(fallback)
        assert await anext(edges) == HandsStoppedSpeaking(last_sample, "desk", ())


async def test_a_barge_in_while_the_output_transport_still_holds_an_utterance_s_audio_cuts_it_and_its_close_still_arrives() -> (
    None
):
    speakers = Speakers()
    params = LocalAudioTransportParams(audio_out_enabled=True, audio_out_sample_rate=16_000)
    speaker = GatedAudioTransport(
        SYSTEM,
        params,
        FloorControl(SYSTEM, lambda _: None),
        _phone(),
        lambda _: None,
        portaudio=lambda: speakers,
        hardware=lambda: Hardware(DefaultDevices(input=1, output=1)),
        make_echo=Room,
    ).output()
    recorded: list[Entry] = []
    utterances = Utterances(SYSTEM, recorded.append)
    keeping = asyncio.create_task(utterances.keep())
    utterance = utterances.heard(API, GONE)
    try:
        async with running([speaker], observers=[Audible(SYSTEM, speaker)]) as run:
            # The device takes its first chunk and holds it: the rest of the line waits in the output transport.
            speakers.speaker.holding = True
            await run.worker.queue_frames([Uttering((utterance,)), *synthesized(20), Uttered((utterance,))])
            await asyncio.sleep(0.1)
            await run.worker.queue_frame(InterruptionFrame())
            await asyncio.sleep(0.1)
            speakers.speaker.holding = False
            async with asyncio.timeout(5):
                await patiently(lambda: bool(recorded), lambda: len(recorded))
    finally:
        speakers.speaker.holding = False
        keeping.cancel()
        await asyncio.gather(keeping, return_exceptions=True)
    [event] = recorded
    assert isinstance(event, WideEvent)
    assert event.facts["fate"] == "barged_in"
    assert speakers.speaker.sounded < 20 * 1600


async def test_what_a_turn_says_after_a_barge_in_it_went_on_through_is_still_its_utterance_s() -> None:
    """Led on again right behind the barge-in, through the output transport's flush of what it held."""
    speakers = Speakers()
    params = LocalAudioTransportParams(audio_out_enabled=True, audio_out_sample_rate=16_000)
    speaker = GatedAudioTransport(
        SYSTEM,
        params,
        FloorControl(SYSTEM, lambda _: None),
        _phone(),
        lambda _: None,
        portaudio=lambda: speakers,
        hardware=lambda: Hardware(DefaultDevices(input=1, output=1)),
        make_echo=Room,
    ).output()
    recorded: list[Entry] = []
    utterances = Utterances(SYSTEM, recorded.append)
    keeping = asyncio.create_task(utterances.keep())
    utterance = utterances.heard(API, GONE)
    try:
        async with running([speaker], observers=[Audible(SYSTEM, speaker)]) as run:
            speakers.speaker.holding = True
            await run.worker.queue_frames([Uttering((utterance,)), *synthesized(20)[:-1]])
            await asyncio.sleep(0.1)
            await run.worker.queue_frames([InterruptionFrame(), Resumed((utterance,))])
            await asyncio.sleep(0.1)
            speakers.speaker.holding = False
            await run.worker.queue_frames([*synthesized(1), Uttered((utterance,))])
            async with asyncio.timeout(5):
                await patiently(lambda: bool(recorded), lambda: len(recorded))
    finally:
        speakers.speaker.holding = False
        keeping.cancel()
        await asyncio.gather(keeping, return_exceptions=True)
    [event] = recorded
    assert isinstance(event, WideEvent)
    assert event.facts["fate"] == "played"


def _speaker(speakers: PortAudio, recorded: list[Entry], *, clock: Clock = SYSTEM) -> GatedAudioTransport:
    params = LocalAudioTransportParams(audio_out_enabled=True, audio_out_sample_rate=16_000)
    return GatedAudioTransport(
        clock,
        params,
        FloorControl(clock, lambda _: None),
        _phone(),
        recorded.append,
        portaudio=lambda: speakers,
        hardware=lambda: Hardware(DefaultDevices(input=1, output=1)),
        make_echo=Room,
    )


def _synthesis(voice: str, clock: Clock = SYSTEM) -> Synthesis:
    return Synthesis(voice, "Hands here.", begun(clock), line=Own("Hands here."))


def _synthesized(synthesis: Synthesis, frames: int, length: int) -> list[Frame]:
    return [
        SpeakingIn(synthesis),
        *(TTSAudioRawFrame(b"\x01\x00" * (length // 2), 16_000, 1) for _ in range(frames)),
        Made(synthesis, 0.01, frames * length / 32_000, None),
    ]


async def _events(recorded: list[Entry], count: int) -> list[dict[str, object]]:
    async with asyncio.timeout(5):
        await patiently(lambda: len(recorded) >= count, lambda: len(recorded))
    return speech(cast(list[WideEvent], recorded))


async def test_through_pipecat_s_own_sender_each_synthesis_plays_whole_chunks_and_is_one_event_once_its_last_byte_is_taken() -> (
    None
):
    speakers, recorded = Speakers(), list[Entry]()
    alba, mary = _synthesis("alba"), _synthesis("mary")
    async with running([_speaker(speakers, recorded).output()]) as run:
        # 3000 bytes each: two of the sender's 1280-byte chunks and a tail of 440, padded to a third.
        await run.worker.queue_frames([*_synthesized(alba, 3, 1000), *_synthesized(mary, 3, 1000)])
        speeches = await _events(recorded, 2)
    assert [(spoken["voice"], spoken["how"], spoken["played_s"], spoken["made_s"]) for spoken in speeches] == [
        ("alba", "made", pytest.approx(0.12), 0.09375),
        ("mary", "made", pytest.approx(0.12), 0.09375),
    ]


async def test_a_barge_in_with_hands_close_queued_behind_its_speech_ends_the_synthesis_once_with_what_of_it_played() -> (
    None
):
    """Pipecat's sender keeps its audio task, and the write in progress, running through this barge-in: the close of what
    hands said is uninterruptible. The TTS had made all of alba's sentence, so the barge-in is in what of it played."""
    speakers, recorded = Speakers(), list[Entry]()
    alba, mary = _synthesis("alba"), _synthesis("mary")
    speaker = _speaker(speakers, recorded).output()
    written = asyncio.Event()
    cut_seen: asyncio.Future[None] = asyncio.Future()

    class Observe(BaseObserver):
        @override
        async def on_push_frame(self, data: FramePushed) -> None:
            if data.source is speaker:
                if isinstance(data.frame, OutputAudioRawFrame) and any(data.frame.audio):
                    written.set()
                if isinstance(data.frame, InterruptionFrame) and not cut_seen.done():
                    cut_seen.set_result(None)

    try:
        speakers.speaker.holding = True
        async with running([speaker], observers=[Observe()]) as run:
            await run.worker.queue_frames([*_synthesized(alba, 20, 3200), Uttered(())])
            await written.wait()
            # Advance the device by one callback. Everything still queued is inaudible.
            take = speakers.speaker.pull
            assert take is not None
            assert take(None, 320, {"current_time": 1.0, "output_buffer_dac_time": 1.0}, 0)[0] == b"\x01\x00" * 320
            await run.worker.queue_frame(InterruptionFrame())
            await cut_seen
            speakers.speaker.holding = False
            await run.worker.queue_frames(_synthesized(mary, 1, 3200))
            speeches = await _events(recorded, 2)
    finally:
        speakers.speaker.holding = False
    [cut, whole] = speeches
    assert (cut["voice"], cut["how"], cut["made_s"], whole["voice"], whole["played_s"]) == (
        "alba",
        "made",
        2.0,
        "mary",
        pytest.approx(0.12),
    )
    assert cut["played_s"] == pytest.approx(0.020)
