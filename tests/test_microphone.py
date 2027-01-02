"""What the gated microphone lets the pipeline hear, decided at capture, with no audio device."""

import asyncio
import contextlib
import threading
import weakref
from collections.abc import AsyncGenerator, Awaitable, Callable, Coroutine, Mapping
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Protocol, cast, override
from unittest.mock import Mock

import pyaudio
import pytest
from conftest import logged, running, speaker_writers
from doorbell import Doorbell
from pipecat.audio.filters.base_audio_filter import BaseAudioFilter
from pipecat.clocks.system_clock import SystemClock
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndWorkerFrame,
    Frame,
    InterruptionFrame,
    OutputAudioRawFrame,
    StartFrame,
    TTSAudioRawFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.services.pocket_tts.tts import PocketTTSService
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.local.audio import (
    LocalAudioInputTransport,
    LocalAudioOutputTransport,
    LocalAudioTransportParams,
)
from pipecat.utils.asyncio.task_manager import TaskManager
from pipecat.utils.base_object import BaseObject
from test_atphone import Page
from test_clipowner import Scripted, Seen
from test_deskdriver import Rig as DeskRig
from test_deskdriver import stopped as stop_desk
from test_echo import DelayedMic
from test_modelswitch import switch
from test_playback import Sampled, ended, own, spoken_line

from hands.clock import SYSTEM
from hands.core.place import ClientCall, Place, PlaybackReceipt, ReadbackReceipt
from hands.core.playback import Bookmark, Line, Own, hands_says
from hands.sessions.audit import Cued, Entry, Logged, Record
from hands.sessions.payload import Rejected
from hands.sessions.wide import WideEvent, begun
from hands.threads import settles_off_loop
from hands.virtualclock import VirtualClock
from hands.voice.atdesk import apply_move
from hands.voice.clipowner import ClipOwner
from hands.voice.clips import Clip, Playhead, Reference, ReferenceFrames, Synthesis
from hands.voice.cues import OPENED, RECEIVED, WORKING, IdleCues, IdleSpeaker, sound
from hands.voice.desk import InputChanged
from hands.voice.desk import Made as DeskMove
from hands.voice.devicechoice import (
    Auto,
    Choices,
    Closed,
    DefaultDevices,
    Hardware,
    Instead,
    Missing,
    Named,
    Off,
    OnDefault,
    OnNamed,
    Placement,
)
from hands.voice.devices import Transport
from hands.voice.echo import Cancelled, Echo, EchoCanceller
from hands.voice.floorcontrol import FloorControl, Framed, GatedAudio, GateWritten
from hands.voice.gateinput import GateInput
from hands.voice.handsvoice import DeskQuiet, HandsStartedSpeaking, HandsStoppedSpeaking
from hands.voice.listening import ListeningMode
from hands.voice.microphone import (
    WRITE_AHEAD_SECS,
    Attached,
    CaptureCallback,
    CaptureStream,
    Devices,
    GatedAudioTransport,
    GatedMicrophone,
    Input,
    NoInput,
    NoOutput,
    Output,
    Playout,
    PortAudio,
    Pull,
)
from hands.voice.modelswitch import Switches
from hands.voice.offeredmodels import OfferedModel
from hands.voice.phone import Pcm, Phone
from hands.voice.player import Player, line_frame
from hands.voice.pushtotalk import LongPressed, Pressed, Released
from hands.voice.synthesis import Chunker, Chunking, Ended, Made, SpeakingIn, Syntheses, Taken
from hands.voice.system import AudioMoved, system_text
from hands.voice.turnstop import TurnOpened

LOUD = b"\x7f\x7f" * 320
SILENCE = bytes(len(LOUD))
CLEANED = b"\x01\x00" * 320  # what the room's canceller makes of anything the microphone hears
REFERENCE = (
    Reference(b"\x02\x00" * 480, 48_000, 1, (Playhead(Synthesis("alba", "Hands here.", begun(SYSTEM), line=Own("Hands here.")), 0.0),)),
) * 2  # what it matched each buffer's two frames with


def _phone() -> Phone:
    return Phone(
        SYSTEM,
        FloorControl(SYSTEM, lambda _: None),
        audio_in_sample_rate=16000,
        audio_out_sample_rate=16000,
        record=lambda _: None,
        speaking=lambda: False,
    )


class Room:
    """An echo canceller that keeps the reference the speaker played and cancels every microphone buffer to CLEANED."""

    def __init__(self) -> None:
        self.references: list[tuple[bytes, int, int, tuple[Playhead, ...]]] = []
        self.rendered_at: list[float] = []
        self.captures: list[bytes] = []

    def add_reference(self, audio: bytes, sample_rate: int, channels: int, playheads: tuple[Playhead, ...], at: float) -> None:
        self.references.append((audio, sample_rate, channels, playheads))
        self.rendered_at.append(at)

    def cancel(self, audio: bytes, sample_rate: int, channels: int, at: float) -> Cancelled:
        self.captures.append(audio)
        return Cancelled(CLEANED, audio, REFERENCE, at)

    def counts(self) -> dict[str, int]:
        return {"frames": len(self.captures), "reference_underruns": 0, "dropped": 0, "resets": 0}


class Rig:
    """The transport on `floor_control` with its PyAudio calls replaced: the clock is set by hand, and the audio the
    microphone pushes to the pipeline is kept, by its own task, as it pushes it."""

    def __init__(self, floor_type: type[FloorControl]) -> None:
        self.clock = VirtualClock()
        self.floor_control = floor_type(self.clock, lambda _: None)
        self.phone = Phone(
            SYSTEM,
            self.floor_control,
            audio_in_sample_rate=16000,
            audio_out_sample_rate=16000,
            record=lambda _: None,
            speaking=lambda: False,
        )
        self.pushed: list[bytes] = []
        # Each pushed frame's sound as the microphone captured it, before the canceller, and what was played over it.
        self.captures: list[bytes] = []
        self.references: list[ReferenceFrames] = []
        self.room = Room()
        params = LocalAudioTransportParams(audio_in_enabled=True, audio_out_enabled=True)
        self.transport = GatedAudioTransport(
            self.clock,
            params,
            self.floor_control,
            self.phone,
            lambda _: None,
            make_echo=lambda: self.room,
        )
        self.speaker = self.transport.output()
        self.microphone = self.transport.input()
        self.microphone._sample_rate = 16000
        self.microphone.attach(cast(PortAudio, SimpleNamespace()), Input(SimpleStream(), "microphone", self.room))
        self.stream = SimpleStream()
        self.speaker.attach(
            cast(PortAudio, SimpleNamespace()), Output(self.stream, "MacBook Pro Speakers", self.room)
        )  # as setup attaches the stream it opened

        async def push_frame(frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
            match frame:
                case GatedAudio():
                    self.pushed.append(frame.audio)
                    self.captures.append(frame.capture)
                    self.references.append(frame.reference)
                case _:
                    pass

        self.microphone.push_frame = push_frame
        # As the pipeline's start starts it.
        self.forwarding = asyncio.create_task(self.microphone._forward())

    async def play(self, audio: bytes, at: float) -> None:
        self.clock.advance_to(at)
        await self.speaker.write_audio_frame(OutputAudioRawFrame(audio=audio, sample_rate=16000, num_channels=1))

    async def tts(self, audio: bytes, at: float) -> None:
        """A chunk of hands' TTS, as Pipecat's sender writes it."""
        self.clock.advance_to(at)
        await self.speaker.write_audio_frame(
            TTSAudioRawFrame(audio=audio, sample_rate=16000, num_channels=1, context_id="reply")
        )

    async def written(self) -> None:
        """Once the speaker's writer has done everything given to it."""
        await cast(Attached, self.speaker.opened).writes.settles(lambda: None)

    async def capture(self, at: float) -> None:
        self.clock.advance_to(at)
        self.microphone._captured(self.room, LOUD, at - 0.04)
        await asyncio.sleep(0.01)


# A rig on the floor control it is given, its processors set up as the pipeline's setup sets them up.
Rigs = Callable[[type[FloorControl]], Awaitable[Rig]]


@pytest.fixture
async def rigs() -> AsyncGenerator[Rigs, None]:
    """`Rig`s, each speaker cleaned up as the test ends, which ends its stream's writer."""
    built: list[Rig] = []

    async def rig(floor_control: type[FloorControl]) -> Rig:
        built.append(Rig(floor_control))
        # The task manager the pipeline's setup gives each processor: their loop, and the tasks that end the pipeline
        # when a device fails.
        manager = TaskManager(loop=asyncio.get_running_loop())
        for processor in (built[-1].microphone, built[-1].speaker):
            await BaseObject.setup(processor, manager)
        return built[-1]

    yield rig
    for each in built:
        each.forwarding.cancel()
        # [LAW:no-silent-failure] what the microphone's task raised fails the test; only the cancel that ends it is let go.
        with contextlib.suppress(asyncio.CancelledError):
            await each.forwarding
        if each.microphone.opened is not None and not each.microphone.detached:
            each.microphone.detach().stream.close()
        await each.speaker.cleanup()


@pytest.fixture
async def devices(rigs: Rigs) -> Rig:
    """The rig on floor control as a run makes it."""
    return await rigs(FloorControl)


class SimpleStream:
    def __init__(self) -> None:
        self.allowed = threading.Event()
        self.allowed.set()
        self.writing = asyncio.Event()
        self.loop = asyncio.get_running_loop()
        self.written: list[bytes] = []
        self.played_at = 0.0
        # Whose each write was, and each synthesis's end, in the order given.
        self.labels: list[Synthesis | Ended | None] = []

    def write(
        self, audio: bytes, synthesis: Synthesis | None, played: Callable[[float], None] | None = None,
        current: Callable[[], bool] = lambda: True,
    ) -> None:
        # A blocking write returns when the device has taken the chunk, about when it has played.
        _ = self.loop.call_soon_threadsafe(self.writing.set)
        _ = self.allowed.wait()
        if not current():
            return
        self.written.append(audio)
        self.labels.append(synthesis)
        if played is not None:
            played(self.played_at)

    def cut(self, _writing: Synthesis | None, /, *, cues: bool = False) -> bool:
        _ = cues
        return False

    def end(self, end: Ended) -> None:
        self.labels.append(end)

    def get_output_latency(self) -> float:
        return 0.0

    def counts(self) -> dict[str, int]:
        return {"pulled": len(self.written), "underrun": 0}

    def start_stream(self) -> None: ...
    def stop_stream(self) -> None: ...
    def close(self) -> None: ...


async def test_the_microphone_is_heard_through_the_canceller_and_only_while_the_gate_is_down(devices: Rig) -> None:
    await devices.capture(at=1.0)  # gate up
    devices.floor_control.move("start", "push-to-talk")
    await devices.capture(at=1.06)
    assert devices.pushed == [SILENCE, CLEANED]
    # Each frame carries what the microphone captured too, muted by the same key: a clip's level before the canceller.
    assert devices.captures == [SILENCE, LOUD]
    # And what the speaker played over it, the canceller's reference, which no gate mutes: what hands said over a clip.
    assert devices.references == [REFERENCE, REFERENCE]
    assert devices.room.captures == [LOUD, LOUD]  # gate up too: the canceller learns the room from every buffer


async def test_the_canceller_hears_the_desk_microphone_while_hands_is_at_the_phone(devices: Rig) -> None:
    devices.floor_control.go("phone")
    await devices.capture(at=1.0)
    assert devices.pushed == []  # the phone's microphone is the pipeline's
    assert devices.room.captures == [LOUD]  # and the canceller takes the speaker's sound in step all the same


@pytest.mark.parametrize("mode", ["off", "wake word", "conversation"])
async def test_mic_mute_drops_the_recording_and_restores_only_fresh_input(devices: Rig, mode: ListeningMode) -> None:
    audio, floor = devices.transport, devices.floor_control
    desk = DeskRig([])
    driving = desk.start(floor=floor)
    try:
        await desk.key_tapped.wait()
        key = desk.keys[0]
        with devices.microphone.watching(lambda ready: key(InputChanged(ready))):
            _ = await desk.owner.choose(mode, "tool")
            async with devices.microphone.overheard() as heard:
                key(Pressed(0))
                key(LongPressed(0))
                await devices.capture(at=1)
                assert floor.gate.turn_open
                audio.mute_mic(True)
                key(Released())
                key(Pressed(1))
                key(LongPressed(1))
                key(Released())
                assert floor.gate.ended == ("dropped",)
                assert floor.gate.state == "up"
                assert audio.deaf
                assert not audio.microphone_lost
                await devices.play(LOUD, at=1.5)
                assert devices.stream.written == [LOUD]
                await devices.capture(at=2)
                audio.mute_mic(False)
                assert desk.owner.mode == mode
                assert floor.gate.state == ("up" if mode == "off" else "listening")
                if mode == "off":
                    key(Pressed(2))
                    key(LongPressed(2))
                # An old callback still on the worker, and the trigger still holding the first buffer.
                await devices.capture(at=2.02)
                await devices.capture(at=2.06)
                fresh = await anext(heard)
                assert fresh.at == pytest.approx(2.02)
                assert fresh.audio == (SILENCE if mode == "off" else CLEANED)
                assert devices.pushed == [CLEANED, CLEANED]
    finally:
        await stop_desk(driving)


async def test_muting_closes_a_follow_up_window_even_if_immediately_unmuted(devices: Rig) -> None:
    desk = DeskRig([])
    driving = desk.start(floor=devices.floor_control)
    try:
        await desk.key_tapped.wait()
        with devices.microphone.watching(lambda ready: desk.keys[0](InputChanged(ready))):
            _ = await desk.owner.choose("off", "tool")
            desk.speech.publish(HandsStoppedSpeaking(0, "desk", ("Go ahead?",)))
            async with desk.changed:
                await desk.changed.wait_for(lambda: bool(desk.windows))
            assert devices.floor_control.gate.state == "listening"
            devices.transport.mute_mic(True)
            devices.transport.mute_mic(False)
            assert devices.floor_control.gate.state == "up"
    finally:
        await stop_desk(driving)


def test_the_device_can_deliver_the_next_buffer_while_processing_is_blocked() -> None:
    clock = VirtualClock()
    started, resume = threading.Event(), threading.Event()
    processed: list[tuple[bytes, float]] = []
    failures: list[Exception] = []
    callbacks: list[CaptureCallback] = []

    def connect(capture: CaptureCallback) -> NoInput:
        callbacks.append(capture)
        return NoInput()

    def process(data: bytes, at: float) -> None:
        started.set()
        resume.wait()
        processed.append((data, at))

    stream = CaptureStream(connect, clock, process, failures.append)
    [capture] = callbacks
    try:
        clock.advance_to(1)
        assert capture(LOUD, 320, {"current_time": 5.0, "input_buffer_adc_time": 4.96}, 0) == (None, pyaudio.paContinue)
        started.wait()
        clock.advance_to(1.04)
        assert capture(SILENCE, 320, {"current_time": 5.02, "input_buffer_adc_time": 4.98}, 0) == (None, pyaudio.paContinue)
        assert processed == []
    finally:
        resume.set()
        stream.close()
    assert failures == []
    assert [data for data, _ in processed] == [LOUD, SILENCE]
    assert [at for _, at in processed] == pytest.approx([0.96, 0.98])


async def test_right_shift_release_delivers_pending_samples_to_the_original_clip() -> None:
    clock = VirtualClock()
    floor = FloorControl(clock, lambda _: None)
    processor = EchoCanceller(DelayedMic)
    floor.desk_source(processor)
    entered, resume = threading.Event(), threading.Event()
    callbacks: list[CaptureCallback] = []
    failures: list[Exception] = []

    def connect(capture: CaptureCallback) -> NoInput:
        callbacks.append(capture)
        return NoInput()

    def process(data: bytes, at: float) -> None:
        if data[0] == 3:
            entered.set()
            _ = resume.wait()
        heard = processor.cancel(data, 16000, 1, at)
        assert heard is not None
        floor.captured("desk", heard.audio, heard.capture, heard.reference, 16000, 1, at=heard.at, source=processor)

    stream = CaptureStream(connect, clock, process, failures.append)
    [capture] = callbacks

    def deliver(index: int) -> None:
        at = 1 + (index - 1) * 0.020
        clock.advance_to(at + 0.020)
        capture(bytes([index, 0]) * 320, 320, {"current_time": at + 0.020, "input_buffer_adc_time": at}, 0)

    clock.advance_to(0.9)
    floor.move("arm", "push-to-talk", captured_at=clock.now())
    floor.move("start", "push-to-talk")
    try:
        for index in range(1, 6):
            deliver(index)
            if index == 3:
                await asyncio.to_thread(entered.wait)
        first = floor.gate.turn
        assert apply_move(floor, DeskMove("stop", "push-to-talk", captured_at=1.095)) == ("stop",)
        assert floor.gate.turn != first
        clock.advance_to(1.105)
        floor.move("arm", "push-to-talk", captured_at=clock.now())
        floor.move("start", "push-to-talk")
        for index in range(6, 9):
            deliver(index)
    finally:
        resume.set()
        await asyncio.to_thread(stream.close)
    assert failures == []
    assert stream.overruns == 0

    async with contextlib.aclosing(floor.frames()) as frames:
        assert isinstance(await anext(frames), GateWritten)  # first press
        assert isinstance(await anext(frames), GateWritten)  # first clip opens
        heard = bytearray()
        async for item in frames:
            if isinstance(item, GateWritten):
                assert item.gate.turn != first
                break
            heard.extend(item.capture)
        # 30 ms of startup padding, then all four 20 ms blocks and 15 ms from
        # the fifth block. The last 5 ms pad the final reference slot with silence.
        assert heard == bytes(960) + b"".join(bytes([n, 0]) * 320 for n in range(1, 5)) + bytes([5, 0]) * 240 + bytes(160)
        assert isinstance(await anext(frames), GateWritten)  # second press
        assert isinstance(await anext(frames), GateWritten)  # second clip opens
        following = await anext(frames)
        assert isinstance(following, GatedAudio)
        # The second press lands inside the following slot. Its samples survive,
        # masked before the press, with the next contiguous buffer following them.
        assert following.capture == bytes(160) + bytes([6, 0]) * 80
        following = await anext(frames)
        assert isinstance(following, GatedAudio)
        assert following.capture == bytes([6, 0]) * 160 + bytes([7, 0]) * 160


async def test_a_late_pair_of_device_callbacks_keeps_both_sample_clocks(devices: Rig) -> None:
    device, clock, room = Device(), devices.clock, devices.room
    stream = Playout(device.open, room, 16000, 1, unfailing, unreported, clock)
    assert device.pull is not None
    capture = callback(devices.microphone, room)
    # Each stream has its own clock origin. The second callbacks both reach Python 8 ms late.
    async with devices.microphone.overheard() as heard:
        for host, elapsed in ((1.0, 0.0), (1.028, 0.020), (1.040, 0.040)):
            clock.advance_to(host)
            _ = device.pull(None, 320, {"current_time": 10 + elapsed, "output_buffer_dac_time": 10.03 + elapsed}, 0)
            _ = capture(
                LOUD, 320, {"current_time": 5 + elapsed, "input_buffer_adc_time": 4.96 + elapsed}, 0
            )
            assert (await anext(heard)).at == pytest.approx(0.96 + elapsed)
    assert room.rendered_at == pytest.approx([1.03, 1.05, 1.07])
    stream.close()


async def test_a_trigger_overhears_the_desk_cleaned_whatever_the_gate_says_and_only_while_it_listens(
    devices: Rig,
) -> None:
    async with devices.microphone.overheard() as heard:
        await devices.capture(at=1.0)  # gate up: the pipeline hears silence, the trigger hears the room
        devices.floor_control.go("phone")
        await devices.capture(at=1.02)  # hands at the phone: the room at the desk is silence to the trigger
        first, second = await anext(heard), await anext(heard)
        assert [first.audio, second.audio] == [CLEANED, bytes(len(CLEANED))]
        assert first.at == pytest.approx(1 - 0.04)
    await devices.capture(at=1.04)
    assert devices.pushed == [SILENCE]


async def test_a_buffer_captured_during_a_hold_is_not_a_new_request_when_the_trigger_reads_it_after_release(
    devices: Rig,
) -> None:
    floor = devices.floor_control
    async with devices.microphone.overheard() as heard:
        _ = floor.move("start", "push-to-talk")
        await devices.capture(1)
        _ = floor.end(floor.gate.turn, "stop", "push-to-talk")
        await devices.capture(1.02)  # Captured at 0.98, while the key was down.
        await devices.capture(1.06)
        assert (await anext(heard)).audio == SILENCE
        assert (await anext(heard)).audio == SILENCE
        assert (await anext(heard)).audio == CLEANED


async def test_a_turn_at_the_desk_and_one_at_the_phone_each_end_as_the_gate_writes_it_with_no_frame_after_it(
    devices: Rig,
) -> None:
    """[LAW:no-ambient-temporal-coupling] a turn ended only as the next frame of its place's microphone came, which a phone
    gone quiet or a call hung up never sends. Here each place sends nothing after its turn's end, and the
    clip owner is given both clips by the microphone's own task, from the gate's writes and the frames in line with them."""
    page, transcriber, seen = Page(devices.clock, devices.floor_control, lambda _: None), Scripted([None, None]), Seen()
    owner = ClipOwner(devices.clock, transcriber, (), lambda _: None)
    async with running([owner, seen]) as run:

        async def push_frame(frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
            await run.worker.queue_frame(frame)

        devices.microphone.push_frame = push_frame
        # At the desk: a press, a buffer captured while it is down, and its release.
        devices.floor_control.move("start", "push-to-talk")
        await devices.capture(at=1.0)
        devices.floor_control.end(devices.floor_control.gate.turn, "stop", "push-to-talk")
        # At the phone: its button takes hands there, a message of its audio, and the button's release.
        page.says("start")
        page.says(Pcm(LOUD))
        page.says("stop")
        await seen.resolved(2)
    assert (devices.floor_control.gate.place, devices.floor_control.gate.ended) == ("phone", ("sent", "sent"))
    # Each sent, and resolved, once, each transcribed over the audio captured before its end and nothing after it.
    assert seen.ends == [("sent", 1), ("sent", 2)]
    assert [each for each in seen.seen if each[0] == "resolved"] == [("resolved", 1), ("resolved", 2)]
    assert [sound.cancelled for sound in transcriber.given] == [CLEANED, LOUD]


class Refusing(Room):
    @override
    def cancel(self, audio: bytes, sample_rate: int, channels: int, at: float) -> Cancelled:
        raise RuntimeError("the audio processing module refused the frame")


async def test_a_device_lost_during_cancellation_cannot_end_its_replacement(devices: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    mic = devices.microphone
    port = FreshPortAudio([])
    failures: list[str] = []

    class Retiring(Refusing):
        @override
        def cancel(self, audio: bytes, sample_rate: int, channels: int, at: float) -> Cancelled:
            _ = mic.detach()
            mic.attach(port, mic.open_stream(port, Room()))
            return super().cancel(audio, sample_rate, channels, at)

    room = Retiring()
    def failed(_processor: object, reason: str, _error: Exception) -> None:
        failures.append(reason)

    monkeypatch.setattr("hands.voice.microphone._ended", failed)
    old = callback(mic, room)
    assert mic.opened is not None
    stream = mic.opened.stream
    _ = old(LOUD, 320, {"current_time": 5.0, "input_buffer_adc_time": 4.96}, 0)
    stream.close()
    assert mic.opened is not None
    assert mic.opened.echo is not room
    assert failures == []


class FailingFloorControl(FloorControl):
    """Floor control that raises on every capture, as a defect in it would."""

    @override
    def captured(
        self,
        place: Place,
        audio: bytes,
        capture: bytes,
        reference: ReferenceFrames,
        sample_rate: int,
        num_channels: int,
        *,
        at: float | None = None,
        source: object | None = None,
    ) -> Framed | None:
        raise RuntimeError("floor control could not place the frame")


# Whatever in the capture fails: the canceller, or floor control as it places the frame.
@pytest.mark.parametrize(
    ("floor_control", "room", "why"),
    [
        (FloorControl, Refusing, "the audio processing module refused the frame"),
        (FailingFloorControl, Room, "floor control could not place the frame"),
    ],
)
async def test_a_capture_that_fails_ends_the_pipeline_rather_than_leaving_hands_deaf(
    rigs: Rigs, floor_control: type[FloorControl], room: type[Room], why: str
) -> None:
    devices = await rigs(floor_control)
    echo = room()
    audio = FreshPortAudio([])
    devices.microphone.attach(audio, devices.microphone.open_stream(audio, echo))
    captured = cast(Callable[[bytes, int, object, int], tuple[None, int]], audio.opened[0]["stream_callback"])
    desk = DeskRig([])
    driving = desk.start(floor=devices.floor_control)
    reporting, finish = asyncio.Event(), asyncio.Event()
    errors: list[str] = []
    pushed: list[tuple[Frame, FrameDirection]] = []
    bell = Doorbell()

    async def push_error(
        error_msg: str,
        exception: Exception | None = None,
        fatal: bool = False,
        category: object = None,
        force_treat_as_permanent: bool = False,
    ) -> None:
        reporting.set()
        await finish.wait()
        errors.append(f"{error_msg}: {exception}")

    async def push_frame(frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        if direction == FrameDirection.UPSTREAM:
            pushed.append((frame, direction))
            bell.ring()

    devices.microphone.push_error = push_error
    devices.microphone.push_frame = push_frame
    try:
        await desk.key_tapped.wait()
        key = desk.keys[0]
        with devices.microphone.watching(lambda ready: key(InputChanged(ready))):
            key(Pressed(1))
            key(LongPressed(1))
            assert captured(LOUD, 320, {"current_time": 5.0, "input_buffer_adc_time": 4.96}, 0) == (None, pyaudio.paContinue)
            await reporting.wait()
            assert captured(LOUD, 320, {"current_time": 5.02, "input_buffer_adc_time": 4.98}, 0) == (None, pyaudio.paAbort)
            key(Released())
            _ = await desk.choose("off")
            assert desk.made == ["arm", "start", "drop"]
    finally:
        finish.set()
        await stop_desk(driving)
    # The hop onto the loop, and the task it starts there, end the pipeline with its end the last thing pushed.
    await bell.until(lambda: bool(pushed))
    assert errors == [f"the microphone stopped: its capture failed: {why}"]
    [(frame, direction)] = pushed
    assert isinstance(frame, EndWorkerFrame)
    assert (frame.reason, direction) == ("the microphone stopped: its capture failed", FrameDirection.UPSTREAM)
    assert devices.pushed == []


async def test_a_capture_that_fails_once_its_loop_has_closed_still_says_why_the_microphone_stopped(rigs: Rigs) -> None:
    """The run has ended, so no pipeline is left to end, but why the device stopped is said, with what it raised."""
    devices = await rigs(FloorControl)
    closed = asyncio.new_event_loop()
    closed.close()
    await BaseObject.setup(devices.microphone, TaskManager(loop=closed))
    portaudio = FreshPortAudio([])
    opened = devices.microphone.open_stream(cast(PortAudio, portaudio), Refusing())
    devices.microphone.attach(portaudio, opened)
    capture = cast(Callable[[bytes, int, object, int], tuple[None, int]], portaudio.opened[-1]["stream_callback"])
    with logged() as lines:
        assert capture(LOUD, 320, {"current_time": 5.0, "input_buffer_adc_time": 4.96}, 0) == (None, pyaudio.paContinue)
        opened.stream.close()
        devices.microphone.detach()
    [line] = lines
    assert isinstance(line, Logged)
    assert (
        line.level,
        line.message.startswith("the microphone stopped: its capture failed"),
        "refused the frame" in line.message,
    ) == (
        "error",
        True,
        True,
    )


async def test_what_the_pipeline_hears_that_cannot_be_handed_on_ends_the_pipeline_rather_than_leaving_hands_deaf(
    devices: Rig,
) -> None:
    """[LAW:no-silent-failure] the microphone's task is the one route of everything the pipeline hears, at either place:
    ended, no turn would end. It ends the pipeline instead, saying why."""
    errors: list[str] = []
    pushed: list[tuple[type[Frame], FrameDirection]] = []

    async def push_error(
        error_msg: str,
        exception: Exception | None = None,
        fatal: bool = False,
        category: object = None,
        force_treat_as_permanent: bool = False,
    ) -> None:
        errors.append(f"{error_msg}: {exception}")

    async def push_frame(frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        match frame:
            case GatedAudio():
                raise RuntimeError("the frame could not be forwarded")
            case _:
                pushed.append((type(frame), direction))

    devices.microphone.push_error = push_error
    devices.microphone.push_frame = push_frame
    devices.floor_control.move("start", "push-to-talk")
    await devices.capture(at=1.0)
    assert errors == ["the microphone stopped: its input could not be forwarded: the frame could not be forwarded"]
    assert pushed == [(GateWritten, FrameDirection.DOWNSTREAM), (EndWorkerFrame, FrameDirection.UPSTREAM)]
    assert devices.forwarding.done()


async def test_stopping_pipeline_input_releases_queued_and_later_capture(devices: Rig) -> None:
    floor = devices.floor_control
    loop = asyncio.get_running_loop()
    entered: asyncio.Future[None] = loop.create_future()
    held: asyncio.Future[None] = loop.create_future()

    async def push_frame(frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        if isinstance(frame, GatedAudio):
            assert direction == FrameDirection.DOWNSTREAM
            entered.set_result(None)
            await held

    def captured(sample: int) -> weakref.ReferenceType[GatedAudio]:
        audio = sample.to_bytes(2, "little") * 320
        framed = floor.captured("desk", audio, audio, None, 16000, 1)
        assert framed is not None
        return weakref.ref(framed.frame)

    devices.microphone.push_frame = push_frame
    floor.move("start", "push-to-talk")
    _ = captured(1)
    await entered
    before_stop = [captured(sample) for sample in (2, 3)]
    assert all(frame() is not None for frame in before_stop)

    assert devices.forwarding.cancel()
    with pytest.raises(asyncio.CancelledError):
        await devices.forwarding
    assert all(frame() is None for frame in before_stop)

    # The separate device callback and gate can still run before device cleanup.
    after_stop = captured(4)
    assert after_stop() is None
    assert floor.end(floor.gate.turn, "stop", "push-to-talk") == ("stop",)


async def test_cancelling_input_before_forwarding_runs_also_releases_capture() -> None:
    floor = FloorControl(VirtualClock(), lambda _: None)
    microphone = GateInput(TransportParams(audio_in_enabled=True), floor, "input failed")
    await BaseObject.setup(microphone, TaskManager(loop=asyncio.get_running_loop()))
    floor.move("start", "push-to-talk")
    audio = bytes(640)

    def captured() -> weakref.ReferenceType[GatedAudio]:
        framed = floor.captured("desk", audio, audio, None, 16000, 1)
        assert framed is not None
        return weakref.ref(framed.frame)

    # The forwarding task is scheduled by start but has yet to take its first step when cancel runs.
    await microphone.start(StartFrame())
    queued = captured()
    await microphone.cancel(CancelFrame())
    assert queued() is None
    later = captured()
    assert later() is None


async def test_a_press_while_the_reply_plays_is_heard_at_once(devices: Rig) -> None:
    await devices.play(LOUD, at=1.0)
    devices.floor_control.move("start", "push-to-talk")
    await devices.capture(at=1.04)  # ADC time 1.0, exactly when the key went down
    assert devices.pushed == [CLEANED]


async def test_silence_given_to_the_speaker_is_no_sound_for_the_heartbeat(devices: Rig) -> None:
    await devices.play(SILENCE, at=1.0)
    assert devices.stream.written == [SILENCE]
    assert devices.speaker.sounded_at is None  # silence padding is no sound for the heartbeat


async def test_a_chunk_whose_write_an_interruption_cancels_is_still_played(devices: Rig) -> None:
    speaker = devices.speaker
    async with speaker.spoken() as edges:
        await speaker.push_frame(BotStartedSpeakingFrame())
        assert isinstance(await anext(edges), HandsStartedSpeaking)
        await speaker.write_transport_frame(SpeakingIn(_synthesis("alba")))
        devices.stream.allowed.clear()
        async def play() -> None:
            await devices.tts(LOUD, at=1)

        pending: Coroutine[object, object, None] = play()
        writing = asyncio.create_task(pending)
        try:
            started = devices.stream.writing
            await started.wait()
            _ = writing.cancel()
            with pytest.raises(asyncio.CancelledError):
                await writing
            await speaker.push_frame(BotStoppedSpeakingFrame())
        finally:
            devices.stream.allowed.set()
        await devices.written()
        assert devices.stream.written == [LOUD]
        assert await anext(edges) == HandsStoppedSpeaking(0.0, "desk", ())


class LostStream:
    """A stream on a device that is gone, as PortAudio leaves it: a write blocks until the stream is stopped, and stopping fails."""

    def __init__(self, log: list[str], name: str) -> None:
        self.log = log
        self.name = name
        self.stopped = threading.Event()
        # What closing it raises, as PortAudio may when the host gives up on a device: nothing, unless a test says.
        self.closing: OSError | None = None

    def write(
        self, _audio: bytes, _synthesis: Synthesis | None, _played: Callable[[float], None] | None = None,
        current: Callable[[], bool] = lambda: True,
    ) -> None:
        self.stopped.wait()
        self.log.append(f"write returned from {self.name}")
        raise OSError(-9986, "Internal PortAudio error")

    def cut(self, _writing: Synthesis | None, /, *, cues: bool = False) -> bool:
        _ = cues
        return False

    def end(self, end: Ended) -> None: ...

    def start_stream(self) -> None:
        self.log.append(f"start {self.name}")

    def get_output_latency(self) -> float:
        return 0.2  # the new speaker's buffer, longer than the one it replaced

    def counts(self) -> dict[str, int]:
        return {"pulled": 0, "underrun": 0}

    def stop_stream(self) -> None:
        self.log.append(f"stop {self.name}")
        self.stopped.set()
        raise OSError(-9986, "Internal PortAudio error")

    def close(self) -> None:
        self.log.append(f"close {self.name}")
        if self.closing is not None:
            raise self.closing


# The devices PortAudio lists, by the fields of its device info hands reads.
BUILT_IN: tuple[Mapping[str, object], ...] = (
    {"name": "MacBook Pro Microphone", "maxInputChannels": 1, "maxOutputChannels": 0},
    {"name": "MacBook Pro Speakers", "maxInputChannels": 0, "maxOutputChannels": 2},
)
DISPLAY: tuple[Mapping[str, object], ...] = (
    {"name": "Studio Display Microphone", "maxInputChannels": 1, "maxOutputChannels": 0},
    {"name": "Studio Display Speakers", "maxInputChannels": 0, "maxOutputChannels": 2},
)


class FreshPortAudio:
    """PortAudio started again: it opens streams on the defaults it lists now, among the `listed` devices."""

    def __init__(self, log: list[str], listed: tuple[Mapping[str, object], ...] = BUILT_IN) -> None:
        self.log = log
        self.listed = listed
        self.opened: list[dict[str, object]] = []
        log.append("start portaudio")

    def get_device_count(self) -> int:
        return len(self.listed)

    def get_device_info_by_index(self, device_index: int) -> object:
        return self.listed[device_index]

    def open(self, **settings: object) -> LostStream:
        side = "microphone" if settings.get("input") else "speaker"
        self.log.append(f"open {side}")
        self.opened.append(settings)
        return LostStream(self.log, f"new {side}")

    def get_format_from_width(self, width: int) -> int:
        return 8

    def get_default_input_device_info(self) -> object:
        return {"name": "MacBook Pro Microphone"}

    def get_default_output_device_info(self) -> object:
        return {"name": "MacBook Pro Speakers"}

    def terminate(self) -> None:
        self.log.append("end portaudio")


AUTO_CHOICES = Choices()


def callback(microphone: GatedMicrophone, room: Echo) -> Callable[[bytes, int, object, int], tuple[None, int]]:
    port = FreshPortAudio([])
    microphone.attach(port, microphone.open_stream(port, room))
    return cast(Callable[[bytes, int, object, int], tuple[None, int]], port.opened[-1]["stream_callback"])


def lost_transport(
    log: list[str],
    events: list[Entry] | None = None,
    choices: Choices = AUTO_CHOICES,
) -> GatedAudioTransport:
    params = LocalAudioTransportParams(audio_in_enabled=True, audio_out_enabled=True)
    hardware = iter([Hardware(DefaultDevices(input=1, output=1)), Hardware(DefaultDevices(input=2, output=2))])
    record: Record = (lambda _: None) if events is None else events.append
    transport = GatedAudioTransport(
        SYSTEM,
        params,
        FloorControl(SYSTEM, lambda _: None),
        _phone(),
        record,
        portaudio=lambda: FreshPortAudio(log),
        hardware=lambda: next(hardware),
        make_echo=Room,
        choices=choices,
    )
    speaker, microphone = transport.output(), transport.input()
    speaker.get_event_loop = asyncio.get_running_loop
    microphone._sample_rate = 16000
    speaker._sample_rate = 24000
    old = Room()
    speaker.attach(cast(PortAudio, SimpleNamespace()), Output(LostStream(log, "old speaker"), "headset", old))
    microphone.attach(cast(PortAudio, SimpleNamespace()), Input(LostStream(log, "old microphone"), "headset", old))
    log.clear()  # the first PortAudio, started by the same factory as every later one
    return transport


Lost = Callable[..., GatedAudioTransport]


@pytest.fixture
async def lost() -> AsyncGenerator[Lost, None]:
    """`lost_transport`, each one built cleaned up as the test ends, which ends its stream's writer."""
    built: list[GatedAudioTransport] = []

    def building(
        log: list[str],
        events: list[Entry] | None = None,
        choices: Choices = AUTO_CHOICES,
    ) -> GatedAudioTransport:
        built.append(lost_transport(log, events, choices))
        return built[-1]

    yield building
    for transport in built:
        await transport.output().cleanup()


async def test_reopening_lets_go_of_the_lost_devices_and_opens_on_the_defaults_as_they_are_now(lost: Lost) -> None:
    log: list[str] = []
    transport = lost(log)
    speaker = transport.output()
    frame = OutputAudioRawFrame(audio=LOUD, sample_rate=24000, num_channels=1)
    stuck = asyncio.create_task(speaker.write_audio_frame(frame))  # the reply playing when the headset went
    await asyncio.sleep(0.01)
    await speaker.set_usable(False)  # as Pipecat's write timeout leaves it

    changes: list[tuple[bool, bool, list[str]]] = []
    with transport.input().watching(lambda ready: changes.append((ready, transport.deaf, log.copy()))):
        adapter: Transport = transport
        devices = await adapter.reopen()
    assert changes == [(False, True, []), (True, False, log)]
    assert devices == Devices(input="MacBook Pro Microphone", output="MacBook Pro Speakers")
    assert log == [
        "stop old speaker", "write returned from old speaker", "close old speaker",  # closed only once no write is inside it
        "stop old microphone", "close old microphone", "end portaudio",
        "start portaudio", "open speaker", "open microphone", "start new speaker", "start new microphone",
    ]  # fmt: skip
    assert transport.opened_on == Placement(OnDefault(2), OnDefault(2))  # read again, as PortAudio listed them again
    with pytest.raises(OSError, match="Internal PortAudio error"):
        await stuck
    assert speaker.is_usable


async def test_a_reopen_keeps_both_mutes_independent_of_physical_devices(lost: Lost) -> None:
    audio = lost([])
    changes: list[bool] = []
    with audio.input().watching(changes.append):
        audio.mute_mic(True)
        audio.mute_output(True)
        await audio.reopen()
        assert (audio.mic_available, audio.output_available) == (True, True)
        assert (audio.mic_muted, audio.output_muted) == (True, True)
        assert changes
        assert not any(changes)
        audio.mute_mic(False)
        assert changes[-1]
        assert (audio.mic_muted, audio.output_muted) == (False, True)
        audio.mute_output(False)
        assert (audio.mic_muted, audio.output_muted) == (False, False)
    await audio.input().cleanup()


async def test_a_reopen_opens_both_streams_on_one_new_canceller_and_reports_the_old_streams_lives(lost: Lost) -> None:
    log: list[str] = []
    events: list[Entry] = []
    transport = lost(log, events)
    old = transport.input().opened
    assert old is not None
    old.echo.cancel(LOUD, 16000, 1, 0.0)  # a buffer heard on the old devices
    old.echo.add_reference(LOUD, 16000, 1, (), 2.0)
    port = FreshPortAudio([])
    extra = transport.input().open_stream(port, old.echo)
    retired = cast(Callable[[bytes, int, object, int], tuple[None, int]], port.opened[-1]["stream_callback"])

    await transport.reopen()

    speaker, microphone = transport.output().opened, transport.input().opened
    assert speaker is not None
    assert microphone is not None
    assert speaker.echo is microphone.echo is not old.echo
    # An old callback cannot feed the new stream or use the reference queued when it detached.
    _ = retired(LOUD, 320, {"current_time": 7.0, "input_buffer_adc_time": 6.98}, 0)
    extra.stream.close()
    assert old.echo.counts()["frames"] == 1
    assert microphone.echo.counts()["frames"] == 0
    assert all(isinstance(event, WideEvent) for event in events)
    assert [
        (event.event, event.outcome, event.facts, dict(event.counts)) for event in cast(list[WideEvent], events)
    ] == [
        ("speaker.let_go", "ok", {"device": "headset"}, {"pulled": 0, "underrun": 0, "underflowed": 0}),
        (
            "microphone.let_go",
            "ok",
            {"device": "headset"},
            {"frames": 1, "reference_underruns": 0, "dropped": 0, "resets": 0},
        ),
    ]


class MicrophoneRefusingPortAudio(FreshPortAudio):
    """PortAudio started again with a speaker that opens, and so starts, and a microphone that refuses to open."""

    @override
    def open(self, **settings: object) -> LostStream:
        if settings.get("input"):
            raise OSError(-9996, "Invalid input device")
        return super().open(**settings)


async def test_a_reopen_whose_microphone_fails_to_open_stops_the_speaker_it_started(lost: Lost) -> None:
    log: list[str] = []
    transport = lost(log)
    transport._portaudio = lambda: MicrophoneRefusingPortAudio(log)
    with pytest.raises(OSError, match="Invalid input device"):
        await transport.reopen()
    assert log[log.index("open speaker") :] == ["open speaker", "stop new speaker", "close new speaker"]


async def test_a_reopen_whose_speaker_cannot_be_let_go_of_still_lets_go_of_the_microphone(lost: Lost) -> None:
    """A stream detached is held by nothing else: one the reopen did not let go of would be stopped and closed by nobody."""
    log: list[str] = []
    transport = lost(log)
    cast(LostStream, cast(Attached, transport.output().opened).stream).closing = OSError(
        -9999, "Unanticipated host error"
    )
    with pytest.raises(OSError, match="Unanticipated host error"):
        await transport.reopen()
    assert log == ["stop old speaker", "close old speaker", "stop old microphone", "close old microphone"]


async def test_a_reopen_whose_canceller_cannot_be_made_ends_no_portaudio_and_starts_none(lost: Lost) -> None:
    """The streams' canceller is made before PortAudio is ended: a processor failure fails the reopen
    with the transport's PortAudio still alive and none started that nothing holds."""
    log: list[str] = []
    transport = lost(log)

    def unmade() -> Echo:
        raise ValueError("Could not open the processor.")

    transport._make_echo = unmade
    with pytest.raises(ValueError, match="Could not open"):
        await transport.reopen()
    assert log == ["stop old speaker", "close old speaker", "stop old microphone", "close old microphone"]


async def test_a_frame_given_while_the_transport_reopens_waits_and_plays_on_the_new_stream(devices: Rig) -> None:
    old = devices.speaker.detach()
    devices.clock.advance_to(1.0)
    writing = asyncio.create_task(
        devices.speaker.write_audio_frame(OutputAudioRawFrame(audio=LOUD, sample_rate=16000, num_channels=1))
    )
    await asyncio.sleep(0.01)
    assert not writing.done()
    assert devices.speaker.sounded_at is None  # nothing has sounded yet
    reopened = SimpleStream()
    devices.speaker.attach(cast(PortAudio, SimpleNamespace()), Output(reopened, "AirPods", devices.room))
    assert await writing is True
    assert reopened.written == [LOUD]
    assert devices.speaker.sounded_at == 1.0
    await devices.speaker.let_go(old)


async def test_a_reopen_ends_the_writer_of_the_stream_it_left_and_starts_the_new_ones(lost: Lost) -> None:
    transport = lost([])
    left = speaker_writers()
    await transport.reopen()
    assert len(left) == 1
    assert speaker_writers() != left
    assert len(speaker_writers()) == 1


async def test_a_reopen_after_the_pipeline_cleaned_up_lets_go_of_the_same_stream_again_and_the_new_stream_plays(
    lost: Lost,
) -> None:
    transport = lost([])
    speaker = transport.output()
    speaker._sample_rate = 16000
    await speaker.cleanup()
    await transport.reopen()
    assert speaker.cue(OPENED) == "desk"


async def test_a_cleanup_still_letting_go_as_a_reopen_attaches_leaves_the_new_streams_writer_open(lost: Lost) -> None:
    transport = lost([])
    speaker = transport.output()
    speaker._sample_rate = 16000
    entered, released = threading.Event(), threading.Event()
    stream = cast(LostStream, cast(Attached, speaker.opened).stream)
    stop = stream.stop_stream

    def stalled() -> None:
        # The first stop stands still; the reopen's own stop of the same stream, behind it, does not.
        stream.stop_stream = stop
        entered.set()
        released.wait()
        stop()

    stream.stop_stream = stalled
    cleaning = asyncio.create_task(speaker.cleanup())
    await asyncio.to_thread(entered.wait)
    await transport.reopen()
    released.set()
    await cleaning
    assert speaker.cue(OPENED) == "desk"


@pytest.mark.parametrize(
    "ignored",
    [{"audio_in_filter": Mock(spec=BaseAudioFilter)}, {"audio_in_passthrough": False}],
    ids=["a filter", "no passthrough"],
)
def test_a_param_only_pipecats_audio_task_applies_is_refused_as_the_transport_is_built(ignored: dict[str, Any]) -> None:
    """[LAW:parse-dont-validate] the gate's stream is forwarded as it is, never through Pipecat's audio task, so a param
    only that task applies is refused, never ignored."""
    params = LocalAudioTransportParams(audio_in_enabled=True, audio_out_enabled=True, **ignored)
    with pytest.raises(ValueError, match="unfiltered"):
        GatedAudioTransport(
            SYSTEM, params, FloorControl(SYSTEM, lambda _: None), _phone(), lambda _: None, make_echo=Room
        )


async def test_the_streams_are_opened_as_pipecat_opens_them() -> None:
    """The sides open their own streams so they can open them again; this is what says a Pipecat upgrade changed how."""
    ours, pipecats = FreshPortAudio([]), FreshPortAudio([])
    params = LocalAudioTransportParams(audio_in_enabled=True, audio_out_enabled=True)
    setup = FrameProcessorSetup(
        clock=SystemClock(),
        task_manager=TaskManager(),
        pipeline_worker=cast(Any, None),
        audio_in_sample_rate=16000,
        audio_out_sample_rate=24000,
    )
    speaker = GatedAudioTransport(
        SYSTEM, params, FloorControl(SYSTEM, lambda _: None), _phone(), lambda _: None, make_echo=Room
    ).output()
    for portaudio, output, input_ in (
        (
            ours,
            speaker,
            GatedAudioTransport(
                SYSTEM,
                params,
                FloorControl(SYSTEM, lambda _: None),
                _phone(),
                lambda _: None,
                make_echo=Room,
            ).input(),
        ),
        (
            pipecats,
            LocalAudioOutputTransport(cast(pyaudio.PyAudio, pipecats), params),
            LocalAudioInputTransport(cast(pyaudio.PyAudio, pipecats), params),
        ),
    ):
        output._py_audio = portaudio
        input_._py_audio = portaudio
        await output.setup(setup)
        await input_.setup(setup)
    await speaker.cleanup()
    assert len(ours.opened) == 2
    # The one difference is chosen: the speaker's period, which Pipecat leaves to the device's low-latency default.
    speaker, microphone = ours.opened
    assert speaker.pop("frames_per_buffer") == 480
    assert [{k: v for k, v in opened.items() if k != "stream_callback"} for opened in (speaker, microphone)] == [
        {k: v for k, v in opened.items() if k != "stream_callback"} for opened in pipecats.opened
    ]


class DeafPortAudio(FreshPortAudio):
    """PortAudio on a Mac whose last input device is gone: it lists no default input."""

    @override
    def get_default_input_device_info(self) -> object:
        raise OSError("No Default Input Device Available")  # as PyAudio raises it: the words alone, no errno


async def test_with_no_microphone_left_the_transport_reopens_to_speak_and_says_it_cannot_hear(lost: Lost) -> None:
    log: list[str] = []
    transport = lost(log)
    transport._portaudio = lambda: DeafPortAudio(log)
    assert not transport.deaf

    devices = await transport.reopen()

    assert devices == Devices(input=None, output="MacBook Pro Speakers")
    # what the heartbeat carries to the menu bar
    assert transport.deaf
    assert transport.microphone_lost
    assert "open microphone" not in log  # nothing to open: the microphone holds a stream of nothing
    assert "start new speaker" in log
    assert isinstance(transport.input()._in_stream, NoInput)

    # A microphone plugged in again is opened by the next reopen, the same way as any other.
    transport._portaudio = lambda: FreshPortAudio(log)
    transport._hardware = lambda: Hardware(DefaultDevices(input=3, output=2))
    log.clear()
    assert (await transport.reopen()).input == "MacBook Pro Microphone"
    assert "open microphone" in log
    assert not transport.deaf


async def test_a_daemon_started_with_no_microphone_runs_rather_than_failing_its_setup() -> None:
    params = LocalAudioTransportParams(audio_in_enabled=True, audio_out_enabled=True)
    transport = GatedAudioTransport(
        SYSTEM,
        params,
        FloorControl(SYSTEM, lambda _: None),
        _phone(),
        lambda _: None,
        portaudio=lambda: DeafPortAudio([]),
        hardware=lambda: Hardware(DefaultDevices(0, 1)),
        make_echo=Room,
    )
    assert not transport.deaf  # nothing is said of hearing before setup opens the microphone
    setup = FrameProcessorSetup(
        clock=SystemClock(),
        task_manager=TaskManager(),
        pipeline_worker=cast(Any, None),
        audio_in_sample_rate=16000,
        audio_out_sample_rate=24000,
    )
    await transport.input().setup(setup)
    assert isinstance(transport.input()._in_stream, NoInput)
    opened = transport.input().opened
    assert opened is not None
    assert opened.device is None
    assert isinstance(opened.stream, NoInput)
    assert transport.deaf
    await transport.input().cleanup()  # and lets go of nothing, without complaint


async def test_a_turns_cue_is_played_at_once_and_a_word_over_it_is_heard(devices: Rig) -> None:
    devices.speaker._sample_rate = 16000  # as setup sets it
    devices.floor_control.move("start", "push-to-talk")
    devices.clock.advance_to(1.0)
    devices.speaker.cue(OPENED)
    await devices.capture(at=1.0)  # a word said over the cue
    await devices.written()
    assert devices.stream.written == [sound(OPENED, 16000, 1)]
    assert devices.pushed == [CLEANED]  # the word said over it, through the canceller
    assert devices.speaker.sounded_at == 1.0


async def test_idle_tones_held_across_a_mute_play_only_for_new_work_or_the_addressed_phone(devices: Rig) -> None:
    speaker = devices.speaker
    speaker._sample_rate = 16000
    heard: list[tuple[ClientCall, bytes]] = []

    def play(destination: ClientCall, audio: bytes) -> asyncio.Future[bool]:
        heard.append((destination, audio))
        delivered: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
        delivered.set_result(True)
        return delivered

    devices.phone.play_for = play
    call = ClientCall("phone", "call")
    owed = IdleCues(devices.clock)
    devices.transport.mute_output(True)
    owed.owe(replace(RECEIVED, reply_to="desk"))
    owed.owe(replace(RECEIVED, reply_to=call))
    owed.owe(WORKING)
    devices.clock.advance(1)
    devices.transport.mute_output(False)
    owed.owe(WORKING)
    bell, recorded = Doorbell(), list[Cued]()

    class Player(Protocol):
        def keep_playing(self, speaker: IdleSpeaker, record: Callable[[Cued], None]) -> Awaitable[None]: ...

    player: Player = owed
    cueing = asyncio.ensure_future(player.keep_playing(speaker, bell.after(recorded.append)))
    try:
        await bell.until(lambda: len(recorded) == 3)
        assert sorted(event.played for event in recorded) == ["desk", "phone", "undelivered"]
        await devices.written()
        assert heard == [(call, sound(RECEIVED.cue, 16000, 1))]
        assert devices.stream.written == [sound(WORKING.cue, 16000, 1)]
    finally:
        cueing.cancel()
        await asyncio.gather(cueing, return_exceptions=True)


async def test_a_cue_never_holds_push_to_talk_on_the_speaker(devices: Rig) -> None:
    devices.speaker._sample_rate = 16000
    devices.stream.allowed.clear()  # a write stuck on a device that is going
    assert devices.speaker.cue(OPENED) == "desk"
    detached = devices.speaker.detach()  # a reopen under way
    assert devices.speaker.cue(OPENED) == "unattached"  # said, so a cue for silence is never recorded as heard
    devices.stream.allowed.set()
    await devices.speaker.let_go(detached)
    assert devices.stream.written == [sound(OPENED, 16000, 1)]


async def test_a_tone_that_fails_to_play_loses_only_the_tone(devices: Rig) -> None:
    devices.speaker._sample_rate = 16000
    written = devices.stream.write

    def stopped(
        audio: bytes, synthesis: Synthesis | None, played: Callable[[float], None] | None = None,
        current: Callable[[], bool] = lambda: True,
    ) -> None:
        _ = audio, synthesis, played, current
        raise OSError("Stream is stopped")

    devices.stream.write = stopped
    devices.speaker.cue(OPENED)
    await devices.written()
    devices.stream.write = written
    await devices.play(LOUD, at=1.0)
    assert devices.stream.written == [LOUD]


async def test_a_desk_reply_finishing_after_a_phone_connects_opens_follow_up_at_the_desk(devices: Rig) -> None:
    synthesis = replace(_synthesis("alba"), reply_to="desk")
    devices.floor_control.go("phone")
    async with devices.speaker.spoken() as events:
        await devices.speaker.push_frame(BotStartedSpeakingFrame())
        await devices.speaker.write_transport_frame(SpeakingIn(synthesis))
        await devices.tts(LOUD, at=1.0)
        await devices.speaker.push_frame(BotStoppedSpeakingFrame())
        assert isinstance(await anext(events), HandsStartedSpeaking)
        assert isinstance(await anext(events), DeskQuiet)
        stopped = await anext(events)
        assert isinstance(stopped, HandsStoppedSpeaking)
        assert stopped.to == "desk"
    assert devices.stream.written == [LOUD]


async def test_disabled_desk_speaker_does_not_confirm_a_spoken_overview(devices: Rig) -> None:
    attached = devices.speaker.opened
    assert attached is not None
    devices.speaker.opened = replace(attached, device=Off())
    synthesis = replace(_synthesis("alba"), reply_to="desk")
    receipt = PlaybackReceipt()
    devices.speaker.syntheses.opened(synthesis)
    await devices.speaker.write_transport_frame(SpeakingIn(synthesis, receipt))
    await devices.tts(LOUD, at=1.00)
    await devices.speaker.write_transport_frame(Ended(synthesis, Made(synthesis, 0.01, 0.02, None)))
    assert not receipt.played


async def test_an_announcement_over_the_disabled_desk_speaker_does_not_restart_hands(
    devices: Rig, monkeypatch: pytest.MonkeyPatch,
) -> None:
    attached = devices.speaker.opened
    assert attached is not None
    devices.speaker.opened = replace(attached, device=Off())

    async def setup_output(setup: FrameProcessorSetup) -> None:
        # The rig has already attached its in-process stream instead of opening PortAudio.
        await BaseOutputTransport.setup(devices.speaker, setup)

    setup: Callable[[FrameProcessorSetup], Awaitable[None]] = setup_output
    monkeypatch.setattr(devices.speaker, "setup", setup)

    async def sample(_service: PocketTTSService, _text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        yield TTSAudioRawFrame(LOUD, 16000, 1, context_id=context_id)

    monkeypatch.setattr(PocketTTSService, "run_tts", sample)
    tts, player = Sampled(), Player(lambda _: None)
    kept: list[OfferedModel] = []
    async with running([player.lines, tts, devices.speaker], [player.watching(tts, devices.speaker)]):
        with pytest.raises(Rejected, match="couldn’t play the announcement"):
            await Switches(player).announced(switch("claude-opus-5-5", kept))
    assert not kept


@pytest.mark.parametrize("chunks", [(True, True), (False, True), (True, False)])
async def test_a_thin_client_confirms_a_question_only_after_every_chunk_is_delivered(
    devices: Rig, chunks: tuple[bool, bool]
) -> None:
    call = ClientCall("phone", "first")
    synthesis = replace(_synthesis("alba"), reply_to=call)
    receipt = PlaybackReceipt()
    devices.speaker._sample_rate = 16000
    devices.phone.drains_readback = lambda destination: destination == call
    results = iter(chunks)

    async def playback(destination: ClientCall, pcm: bytes, rate: int) -> bool:
        assert destination == call
        assert pcm == LOUD * 50
        assert rate == 16000
        return next(results)

    devices.phone.play_readback = playback
    devices.speaker.syntheses.opened(synthesis)
    await devices.speaker.write_transport_frame(SpeakingIn(synthesis, receipt))
    await devices.tts(LOUD * 50, at=1.00)
    await devices.tts(LOUD * 50, at=2.00)
    assert not receipt.played
    await devices.speaker.write_transport_frame(Ended(synthesis, Made(synthesis, 0.01, 2.0, None)))
    assert receipt.played == all(chunks)


@pytest.mark.parametrize("shared", [False, True], ids=["direct", "conversation-on-phone"])
@pytest.mark.parametrize("readback", [False, True], ids=["answer", "readback"])
async def test_native_hub_generated_readback_waits_for_the_callers_speaker(devices: Rig, shared: bool, readback: bool) -> None:
    call = ClientCall("mac", "first")
    devices.floor_control.go("phone", call)
    synthesis = replace(_synthesis("alba"), reply_to="conversation" if shared else call)
    receipt = ReadbackReceipt() if readback else PlaybackReceipt()
    loop = asyncio.get_running_loop()
    heard: asyncio.Future[bytes] = loop.create_future()
    drained: asyncio.Future[bool] = loop.create_future()

    async def playback(destination: ClientCall, pcm: bytes, rate: int) -> bool:
        assert destination == call
        assert rate == 16000
        heard.set_result(pcm)
        return await drained

    def native(destination: ClientCall) -> bool:
        return destination == call

    devices.speaker._sample_rate = 16000
    devices.phone.drains_readback = native
    devices.phone.play_readback = playback
    devices.speaker.syntheses.opened(synthesis)
    await devices.speaker.write_transport_frame(SpeakingIn(synthesis, receipt))
    await devices.tts(LOUD, at=1.00)
    await devices.tts(LOUD, at=1.02)
    class Writes(Protocol):
        def write_transport_frame(self, frame: Frame) -> Awaitable[None]: ...

    writer: Writes = devices.speaker
    done = asyncio.ensure_future(writer.write_transport_frame(Ended(synthesis, Made(synthesis, 0.01, 0.04, None))))
    assert await heard == LOUD * 2
    assert not receipt.played
    player = Player(lambda _: None)
    line = spoken_line(Own(synthesis.text))
    line.reply_to, line.receipt = synthesis.reply_to, receipt
    player.handed(line)
    player.played(line)
    cut = player.next_barge_in()
    player.played(InterruptionFrame())
    drained.set_result(True)
    await done
    assert receipt.played
    assert (await cut)[synthesis.reply_to] == Bookmark((line.line,), 0)


async def test_long_native_choices_play_in_segments_before_the_list_becomes_selectable(devices: Rig) -> None:
    call = ClientCall("mac", "choices")
    synthesis = replace(_synthesis("alba"), reply_to=call)
    receipt = ReadbackReceipt()
    devices.speaker._sample_rate = 16000
    counts: list[int] = []

    def native(destination: ClientCall) -> bool:
        return destination == call

    async def play(destination: ClientCall, pcm: bytes, rate: int) -> bool:
        assert destination == call
        assert rate == 16000
        assert not receipt.played
        counts.append(len(pcm))
        return True

    devices.phone.drains_readback = native
    devices.phone.play_readback = play
    devices.speaker.syntheses.opened(synthesis)
    await devices.speaker.write_transport_frame(SpeakingIn(synthesis, receipt))
    for second in range(61):
        await devices.tts(bytes(32000), at=second)
        assert len(counts) == second + 1
    await devices.tts(bytes(400), at=61)
    await devices.speaker.write_transport_frame(Ended(synthesis, Made(synthesis, 0.01, 61.0125, None)))
    assert counts == [32000] * 61 + [400]
    assert receipt.played


async def test_each_chunk_of_tts_is_written_as_the_synthesis_the_sender_last_wrote_the_start_of_and_a_cue_as_nobody_s(
    devices: Rig,
) -> None:
    devices.speaker._sample_rate = 16000
    alba, mary = _synthesis("alba"), _synthesis("mary")
    await devices.tts(LOUD, at=1.0)  # before any synthesis: nobody's
    await devices.speaker.write_transport_frame(SpeakingIn(alba))
    await devices.tts(LOUD, at=1.02)
    await devices.play(
        LOUD, at=1.03
    )  # the transport's own silence or padding: nobody's, and alba's next chunk still hers
    await devices.tts(LOUD, at=1.04)
    await devices.speaker.write_transport_frame(Ended(alba, "stopped"))
    await devices.speaker.write_transport_frame(SpeakingIn(mary))
    await devices.tts(LOUD, at=1.06)
    devices.speaker.cue(OPENED)
    await devices.written()
    assert [(label.synthesis, label.how) if isinstance(label, Ended) else label for label in devices.stream.labels] == [
        None,
        alba,
        None,
        alba,
        (alba, "stopped"),
        mary,
        None,
    ]


async def test_a_synthesis_s_end_goes_where_its_bytes_went_through_a_reopen_until_that_stream_s_writer_has_closed(
    devices: Rig,
) -> None:
    events: list[WideEvent] = []
    devices.speaker.syntheses = Syntheses(events.append)
    alba, mary = _synthesis("alba"), _synthesis("mary")
    devices.speaker.syntheses.opened(alba)
    devices.speaker.syntheses.opened(mary)
    detached = devices.speaker.detach()  # a reopen under way, the old stream still being let go of
    await devices.speaker.write_transport_frame(Ended(alba, "stopped"))
    await devices.written()
    assert [label.synthesis for label in devices.stream.labels if isinstance(label, Ended)] == [alba]
    await devices.speaker.let_go(detached)
    # Its writer closed, every byte the old stream held has been told: nothing of mary's is still to play.
    await devices.speaker.write_transport_frame(Ended(mary, "stopped"))
    assert [event.facts["voice"] for event in events] == ["mary"]


def test_the_canceller_is_given_the_syntheses_in_each_buffer_the_device_takes_and_where_in_each_it_began() -> None:
    room, device = Room(), Device()
    playout = Playout(device.open, room, 16000, 1, unfailing, unreported, VirtualClock())
    alba, mary = _synthesis("alba"), _synthesis("mary")
    playout.write(LOUD[:400], alba)
    playout.write(LOUD[:400], mary)
    device.take()  # 640 bytes: all of alba's, and 240 of mary's
    device.take()  # the rest of mary's, then silence
    device.take()  # silence
    assert [playheads for *_, playheads in room.references] == [
        (Playhead(alba, 0.0), Playhead(mary, 0.0)),
        (Playhead(mary, 0.0075),),
        (),
    ]


async def test_a_chunk_queued_behind_a_cue_is_played_after_the_cue(devices: Rig) -> None:
    devices.speaker._sample_rate = 16000
    devices.stream.allowed.clear()
    devices.speaker.cue(OPENED)  # the barge-in's tone, still going to the device
    writing = asyncio.create_task(
        devices.speaker.write_audio_frame(OutputAudioRawFrame(audio=LOUD, sample_rate=16000, num_channels=1))
    )
    await devices.stream.writing.wait()
    devices.stream.allowed.set()
    await writing
    assert devices.stream.written == [
        sound(OPENED, 16000, 1),
        LOUD,
    ]  # the order the room hears them, and the canceller with it


async def test_the_speaker_is_idle_while_neither_hands_nor_the_user_is_speaking(
    monkeypatch: pytest.MonkeyPatch, devices: Rig
) -> None:
    pushed: list[tuple[Frame, FrameDirection]] = []

    def passed(_self: object, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> asyncio.Future[None]:
        pushed.append((frame, direction))
        finished: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        finished.set_result(None)
        return finished

    # Pipecat's sender pushes each edge of hands' speech through the transport, downstream and up.
    monkeypatch.setattr(BaseOutputTransport, "push_frame", passed)
    assert devices.speaker.idle.is_set()
    await devices.speaker.push_frame(BotStartedSpeakingFrame())
    assert not devices.speaker.idle.is_set()
    await devices.speaker.push_frame(BotStartedSpeakingFrame(), FrameDirection.UPSTREAM)
    await devices.speaker.push_frame(BotStoppedSpeakingFrame())
    assert devices.speaker.idle.is_set()
    # The user's turn is speech too, from its first clip's opening, whether or not it has cut hands off: `idle` waits for
    # both sides, whichever stops last.
    await devices.speaker.push_frame(TurnOpened(clip=Clip(1, "conversation mode")))
    await devices.speaker.push_frame(BotStartedSpeakingFrame())
    await devices.speaker.push_frame(BotStoppedSpeakingFrame())
    assert not devices.speaker.idle.is_set()
    await devices.speaker.push_frame(UserStoppedSpeakingFrame())
    assert devices.speaker.idle.is_set()
    assert [direction for _, direction in pushed] == [
        FrameDirection.DOWNSTREAM, FrameDirection.UPSTREAM, *([FrameDirection.DOWNSTREAM] * 5)
    ]


class Device:
    """A speaker device as PortAudio drives a callback stream: it takes a buffer whenever the test says it does."""

    def __init__(self, clock: VirtualClock | None = None) -> None:
        self.clock = clock or VirtualClock()
        self.pull: Pull | None = None
        self.log: list[str] = []

    def open(self, pull: Pull) -> "Device":
        self.pull = pull
        return self

    def take(self, frames: int = 320, *, latency: float = 0.0) -> tuple[bytes, int]:
        assert self.pull is not None, "the playout opens its stream as it is made"
        now = self.clock.now()
        return self.pull(None, frames, {"current_time": now, "output_buffer_dac_time": now + latency}, 0)

    def start_stream(self) -> None: ...

    def stop_stream(self) -> None:
        self.log.append("stop")

    def close(self) -> None: ...


def unfailing(error: Exception) -> None:
    raise AssertionError(f"the playout failed: {error}")


def unreported(taken: Taken) -> None:
    pass


# A sentence of hands' that asks nothing, for a synthesis whose words do not matter.
HANDS_HERE = Own("Hands here.")


def _synthesis(voice: str, line: Line = HANDS_HERE) -> Synthesis:
    return Synthesis(voice, line.text, begun(SYSTEM), line=line)


def test_padded_audio_ends_at_the_last_audible_sample() -> None:
    clock, device, synthesis = VirtualClock(), Device(), _synthesis("alba")
    chunker, size = Chunker(), Chunking(size=1280, rate=16000)
    _ = chunker.speaking_in(SpeakingIn(synthesis), size)
    assert not chunker.heard(TTSAudioRawFrame(CLEANED[:320], 16000, 1), size)
    padded, end = chunker.made(Made(synthesis, 0.01, 0.1, None), size)
    assert isinstance(padded, TTSAudioRawFrame)
    assert isinstance(end, Ended)
    stream = Playout(device.open, Room(), 16000, 1, unfailing, unreported, clock)
    played: list[float] = []
    stream.write(padded.audio, synthesis, played.append)
    stream.end(end)
    assert device.take(latency=0.125)[0] == CLEANED[:320] + bytes(320)
    clock.advance(0.02)
    assert device.take(latency=0.125)[0] == SILENCE
    assert played == [0.125 + 0.010]


@pytest.mark.parametrize(("said", "asked"), [(Own("Should I push?"), ("Should I push?",)), (Own("Done, it is made."), ())])
@pytest.mark.parametrize("sender_first", [True, False])
async def test_only_the_last_spoken_sample_starts_the_window_in_either_order_with_what_it_asked(
    devices: Rig, sender_first: bool, said: Own, asked: tuple[str, ...]
) -> None:
    speaker, clock, device = devices.speaker, devices.clock, Device(devices.clock)
    await speaker.let_go(speaker.detach())
    stream = Playout(device.open, devices.room, 16000, 1, unfailing, unreported, clock)
    speaker.attach(cast(PortAudio, SimpleNamespace()), Output(stream, "speaker", devices.room))
    async with speaker.spoken() as edges:
        await speaker.push_frame(BotStartedSpeakingFrame())
        assert isinstance(await anext(edges), HandsStartedSpeaking)
        await speaker.write_transport_frame(SpeakingIn(_synthesis("alba", said)))
        await devices.tts(LOUD, at=1)
        await devices.tts(LOUD[:320], at=1)
        stream.write(LOUD, None)  # a cue follows speech in the same device buffer
        if sender_first:
            await speaker.push_frame(BotStoppedSpeakingFrame())
        assert device.take(latency=0.125)[0] == LOUD
        clock.advance_to(1.02)
        assert device.take(latency=0.125)[0] == LOUD[:320] * 2
        # 20 ms in the first callback, then 10 ms in the second, then just the cue.
        last_word = 1.02 + 0.125 + 0.010
        await clock.scheduled(last_word)
        clock.advance_to(last_word)
        if not sender_first:
            assert await anext(edges) == DeskQuiet(asked)
            clock.advance(0.2)
            await speaker.push_frame(BotStoppedSpeakingFrame())
        assert await anext(edges) == HandsStoppedSpeaking(last_word, "desk", asked)


async def test_what_hands_asked_is_read_off_all_it_said_at_the_desk_since_it_last_stopped_speaking(devices: Rig) -> None:
    speaker, clock, device = devices.speaker, devices.clock, Device(devices.clock)
    await speaker.let_go(speaker.detach())
    stream = Playout(device.open, devices.room, 16000, 1, unfailing, unreported, clock)
    speaker.attach(cast(PortAudio, SimpleNamespace()), Output(stream, "speaker", devices.room))
    async with speaker.spoken() as edges:
        # The brain asks, and news hands passes on follows in the same breath: the question is still put to the user.
        await speaker.push_frame(BotStartedSpeakingFrame())
        assert isinstance(await anext(edges), HandsStartedSpeaking)
        await speaker.write_transport_frame(SpeakingIn(_synthesis("alba", Own("Should I push?"))))
        await devices.tts(LOUD, at=1)
        await speaker.write_transport_frame(SpeakingIn(_synthesis("alba", hands_says("Session docs has exited."))))
        await devices.tts(LOUD, at=1)
        await speaker.push_frame(BotStoppedSpeakingFrame())
        assert device.take(latency=0.125)[0] == LOUD
        clock.advance_to(1.02)
        assert device.take(latency=0.125)[0] == LOUD
        await clock.scheduled(1.02 + 0.125 + 0.020)
        clock.advance_to(1.02 + 0.125 + 0.020)
        assert await anext(edges) == HandsStoppedSpeaking(1.02 + 0.125 + 0.020, "desk", ("Should I push?",))
        # Hands' next words are heard on their own: news alone asks nothing.
        await speaker.push_frame(BotStartedSpeakingFrame())
        assert isinstance(await anext(edges), HandsStartedSpeaking)
        await speaker.write_transport_frame(SpeakingIn(_synthesis("alba", hands_says("Session billing has exited."))))
        await devices.tts(LOUD, at=2)
        await speaker.push_frame(BotStoppedSpeakingFrame())
        assert device.take(latency=0.125)[0] == LOUD
        await clock.scheduled(2 + 0.125 + 0.020)
        clock.advance_to(2 + 0.125 + 0.020)
        assert await anext(edges) == HandsStoppedSpeaking(2 + 0.125 + 0.020, "desk", ())


async def test_hands_stops_as_the_speaker_its_last_sample_waited_on_is_taken_away(devices: Rig) -> None:
    speaker, clock, device = devices.speaker, devices.clock, Device(devices.clock)
    await speaker.let_go(speaker.detach())
    stream = Playout(device.open, devices.room, 16000, 1, unfailing, unreported, clock)
    speaker.attach(cast(PortAudio, SimpleNamespace()), Output(stream, "speaker", devices.room))
    async with speaker.spoken() as edges:
        await speaker.push_frame(BotStartedSpeakingFrame())
        assert isinstance(await anext(edges), HandsStartedSpeaking)
        await speaker.write_transport_frame(SpeakingIn(_synthesis("alba", Own("Ready to merge?"))))
        await devices.tts(LOUD, at=1)
        await speaker.push_frame(BotStoppedSpeakingFrame())
        # The sender is done and the last sample has not played when the speaker goes: it never will, so hands stops
        # there, its words not having reached the desk.
        clock.advance_to(1.05)
        await speaker.let_go(speaker.detach())
        assert await anext(edges) == HandsStoppedSpeaking(1.05, "undelivered", ("Ready to merge?",))
        # The next words are judged on their own.
        stream = Playout(device.open, devices.room, 16000, 1, unfailing, unreported, clock)
        speaker.attach(cast(PortAudio, SimpleNamespace()), Output(stream, "speaker", devices.room))
        await speaker.push_frame(BotStartedSpeakingFrame())
        assert isinstance(await anext(edges), HandsStartedSpeaking)
        await speaker.write_transport_frame(SpeakingIn(_synthesis("alba", Own("Done."))))
        await devices.tts(LOUD, at=2)
        await speaker.push_frame(BotStoppedSpeakingFrame())
        assert device.take(latency=0.125)[0] == LOUD
        await clock.scheduled(2 + 0.125 + 0.020)
        clock.advance_to(2 + 0.125 + 0.020)
        assert await anext(edges) == HandsStoppedSpeaking(2 + 0.125 + 0.020, "desk", ())


def test_the_canceller_is_given_what_the_device_takes_as_it_takes_it_silence_included() -> None:
    """The reference keeps the device's time through a silence, so a reading's opening meets its echo where the last
    reading's did: written ahead instead, it moved against its echo by where the first write fell."""
    room, device = Room(), Device()
    playout = Playout(device.open, room, 16000, 1, unfailing, unreported, VirtualClock())
    taken = [device.take(latency=0.03)]  # nothing written yet: the device plays silence, and the canceller is given it
    playout.write(LOUD[:400], None)  # a reading's first chunk, ending partway through the device's next buffer
    taken += [device.take(), device.take()]
    assert [audio for audio, _ in taken] == [SILENCE, LOUD[:400] + bytes(240), SILENCE]
    assert room.references == [(audio, 16000, 1, ()) for audio, _ in taken]
    assert room.rendered_at[0] == pytest.approx(0.03)
    # Three 20 ms buffers, two 10 ms frames each; the frames wholly of silence are the ones nothing was written for.
    assert playout.counts() == {"pulled": 6, "underrun": 4, "underflowed": 0}


def test_a_callback_portaudio_flags_underflowed_is_counted() -> None:
    device = Device()
    playout = Playout(device.open, Room(), 16000, 1, unfailing, unreported, VirtualClock())
    assert device.pull is not None
    device.pull(None, 320, {"current_time": 0.0, "output_buffer_dac_time": 0.02}, pyaudio.paOutputUnderflow)
    device.pull(None, 320, {"current_time": 0.0, "output_buffer_dac_time": 0.02}, 0)
    assert playout.counts() == {"pulled": 4, "underrun": 4, "underflowed": 1}


def test_a_write_waits_until_the_write_ahead_has_room_for_all_of_it_and_goes_on_as_the_device_takes_sound() -> None:
    device = Device()
    playout = Playout(device.open, Room(), 16000, 1, unfailing, unreported, VirtualClock())
    playout.write(bytes(round(16000 * WRITE_AHEAD_SECS) * 2 - 2), None)  # a write-ahead full but for one sample
    writing = threading.Thread(target=playout.write, args=(LOUD, ()))
    writing.start()
    writing.join(0.05)
    assert writing.is_alive()  # waits, as a blocking stream's write does on a buffer without room for it
    device.take()
    writing.join(1)
    assert not writing.is_alive()


def test_stopping_the_stream_releases_a_waiting_write_and_refuses_it() -> None:
    """What lets a reopen go on when the device is gone and takes nothing more."""
    device = Device()
    playout = Playout(device.open, Room(), 16000, 1, unfailing, unreported, VirtualClock())
    playout.write(bytes(round(16000 * WRITE_AHEAD_SECS) * 2), None)
    refused: list[OSError] = []

    def write() -> None:
        try:
            playout.write(LOUD, None)
        except OSError as error:
            refused.append(error)

    writing = threading.Thread(target=write)
    writing.start()
    writing.join(0.05)
    playout.stop_stream()
    writing.join(1)
    assert [str(error) for error in refused] == ["the speaker stream is stopped"]
    assert device.log == ["stop"]


async def test_a_write_to_no_output_runs_no_further_ahead_of_the_sound_than_a_device_lets_it_on_the_output_s_clock() -> (
    None
):
    """The pipeline's hearing of its own speech is paced by the write, as a device's playout paces it."""
    clock = VirtualClock()
    nothing = NoOutput(clock, 1000, 1, unreported)
    # 300 ms of 16-bit mono at 1 kHz, of which WRITE_AHEAD_SECS is let go ahead: the write ends at the move that brings
    # what is yet to play down to it, and not before.
    writing = settles_off_loop(lambda: nothing.write(bytes(2 * 300), None), "the write")
    await clock.sleeping(0.3 - WRITE_AHEAD_SECS)
    clock.advance(0.3 - WRITE_AHEAD_SECS)
    await writing
    # The next is paced from where the first is still playing, not from now.
    writing = settles_off_loop(lambda: nothing.write(bytes(2 * 300), None), "the next write")
    await clock.sleeping(0.6 - WRITE_AHEAD_SECS)
    assert clock.waking == (0.6 - WRITE_AHEAD_SECS,)
    clock.advance_to(0.6 - WRITE_AHEAD_SECS)
    await writing


async def test_stopping_no_output_refuses_every_write_waiting_out_its_time_and_each_after() -> None:
    clock = VirtualClock()
    nothing = NoOutput(clock, 1000, 1, unreported)
    first = settles_off_loop(lambda: nothing.write(bytes(2 * 300), None), "the first write")
    await clock.sleeping(0.3 - WRITE_AHEAD_SECS)
    second = settles_off_loop(lambda: nothing.write(bytes(2 * 300), None), "the second write")
    await clock.sleeping(0.6 - WRITE_AHEAD_SECS)
    nothing.stop_stream()
    for waiting in (first, second):
        with pytest.raises(OSError, match="the speaker stream is stopped"):
            await waiting
    with pytest.raises(OSError, match="the speaker stream is stopped"):
        nothing.write(bytes(2), None)
    assert clock.now() == 0.0


class Deafened(Room):
    @override
    def add_reference(self, audio: bytes, sample_rate: int, channels: int, playheads: tuple[Playhead, ...], at: float) -> None:
        raise RuntimeError("the audio processing module refused the frame")


async def test_a_playout_the_canceller_fails_ends_the_pipeline_rather_than_leaving_hands_mute(devices: Rig) -> None:
    devices.speaker._sample_rate = 16000
    errors: list[str] = []
    pushed: list[tuple[Frame, FrameDirection]] = []
    bell = Doorbell()

    async def push_error(
        error_msg: str,
        exception: Exception | None = None,
        fatal: bool = False,
        category: object = None,
        force_treat_as_permanent: bool = False,
    ) -> None:
        errors.append(f"{error_msg}: {exception}")

    async def push_frame(frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        pushed.append((frame, direction))
        bell.ring()

    devices.speaker.push_error = push_error
    devices.speaker.push_frame = push_frame
    portaudio = FreshPortAudio([])
    devices.speaker.open_stream(cast(PortAudio, portaudio), Deafened())
    pull = cast(Pull, portaudio.opened[-1]["stream_callback"])
    assert pull(None, 320, {"current_time": 0.0, "output_buffer_dac_time": 0.02}, 0)[1] == pyaudio.paAbort
    # As for the microphone: the pipeline's end is the last thing pushed.
    await bell.until(lambda: bool(pushed))
    assert errors == ["the speaker stopped: its playout failed: the audio processing module refused the frame"]
    [(frame, direction)] = pushed
    assert isinstance(frame, EndWorkerFrame)
    assert (frame.reason, direction) == ("the speaker stopped: its playout failed", FrameDirection.UPSTREAM)


def opened(portaudio: FreshPortAudio) -> dict[str, object]:
    """The device index each stream `portaudio` opened was opened on, None for the default."""
    return {
        "speaker" if settings.get("output") else "microphone": settings.get(
            "output_device_index", settings.get("input_device_index")
        )
        for settings in portaudio.opened
    }


async def test_a_side_on_auto_opens_on_the_default_whatever_else_is_plugged_in(lost: Lost) -> None:
    log: list[str] = []
    transport = lost(log)
    portaudio = FreshPortAudio(log, BUILT_IN + DISPLAY)
    transport._portaudio = lambda: portaudio
    assert await transport.reopen() == Devices(input="MacBook Pro Microphone", output="MacBook Pro Speakers")
    assert opened(portaudio) == {"speaker": None, "microphone": None}


async def test_a_named_device_is_opened_whatever_the_default_and_kept_to_while_the_default_moves(lost: Lost) -> None:
    log: list[str] = []
    transport = lost(log, choices=Choices(Named("Studio Display Microphone"), Named("Studio Display Speakers")))
    portaudio = FreshPortAudio(log, BUILT_IN + DISPLAY)
    transport._portaudio = lambda: portaudio
    there = Hardware(
        DefaultDevices(1, 1),
        {"MacBook Pro Microphone": 10, "Studio Display Microphone": 11}.get,
        {"MacBook Pro Speakers": 20, "Studio Display Speakers": 21}.get,
    )
    transport._hardware = lambda: there

    assert await transport.reopen() == Devices(input="Studio Display Microphone", output="Studio Display Speakers")
    assert opened(portaudio) == {"speaker": 3, "microphone": 2}  # by where PortAudio lists them
    assert transport.opened_on == Placement(
        OnNamed("Studio Display Microphone", 11), OnNamed("Studio Display Speakers", 21)
    )
    # The default moving changes nothing of where they are wanted, so the follower reopens nothing.
    transport._hardware = lambda: Hardware(DefaultDevices(5, 5), there.inputs, there.outputs)
    assert transport.wanted() == transport.opened_on


async def test_a_named_device_that_is_missing_falls_back_to_the_default_and_says_so(lost: Lost) -> None:
    log: list[str] = []
    transport = lost(log, choices=Choices(Named("Studio Display Microphone"), Named("Studio Display Speakers")))
    portaudio = FreshPortAudio(log, BUILT_IN)
    transport._portaudio = lambda: portaudio

    devices = await transport.reopen()

    assert devices == Devices(
        input=Instead("Studio Display Microphone", "MacBook Pro Microphone"),
        output=Instead("Studio Display Speakers", "MacBook Pro Speakers"),
    )
    assert opened(portaudio) == {"speaker": None, "microphone": None}
    assert not transport.deaf
    assert transport.opened_on == Placement(
        OnDefault(2), OnDefault(2)
    )  # on the default, followed as it moves, until the display is back
    assert (
        system_text(AudioMoved(devices))
        == "Audio moved: listening on MacBook Pro Microphone in place of the missing Studio Display Microphone, speaking on MacBook Pro Speakers in place of the missing Studio Display Speakers."
    )

    # With no default input either, the microphone is on nothing, and says which device it missed.
    transport._portaudio = lambda: DeafPortAudio(log, BUILT_IN[1:])
    transport._hardware = lambda: Hardware(DefaultDevices(3, 2))
    assert (await transport.reopen()).input == Missing("Studio Display Microphone")
    assert transport.deaf
    assert isinstance(transport.input()._in_stream, NoInput)


async def test_a_side_left_off_opens_no_device_and_the_other_opens_as_chosen(lost: Lost) -> None:
    log: list[str] = []
    transport = lost(log, choices=Choices(Off(), Off()))
    portaudio = FreshPortAudio(log, BUILT_IN + DISPLAY)
    transport._portaudio = lambda: portaudio

    assert await transport.reopen() == Devices(input=Off(), output=Off())
    assert (transport.mic_available, transport.output_available) == (False, False)
    assert (transport.mic_muted, transport.output_muted) == (False, False)

    assert portaudio.opened == []
    # Turned off by config.toml, the microphone hears nothing and is not lost: the heartbeat is not told of a fault.
    assert transport.deaf
    assert not transport.microphone_lost
    assert transport.opened_on == Placement(Closed(), Closed())
    assert isinstance(transport.input()._in_stream, NoInput)
    # What hands says goes nowhere, and the speaker writes it as it writes to a device.
    attached = transport.output().opened
    assert attached is not None
    assert isinstance(attached.stream, NoOutput)
    attached.stream.write(LOUD, None)
    assert attached.stream.counts() == {"pulled": 0, "underrun": 0, "underflowed": 0}

    # Only the speaker off: the microphone is on the default, and hears.
    transport = lost(log, choices=Choices(Auto(), Off()))
    portaudio = FreshPortAudio(log, BUILT_IN)
    transport._portaudio = lambda: portaudio
    assert await transport.reopen() == Devices(input="MacBook Pro Microphone", output=Off())
    assert not transport.deaf
    assert opened(portaudio) == {"microphone": None}


async def test_a_desk_readback_is_confirmable_only_after_the_last_sample_plays(devices: Rig) -> None:
    speaker, clock, device = devices.speaker, devices.clock, Device(devices.clock)
    await speaker.let_go(speaker.detach())
    stream = Playout(device.open, devices.room, 16000, 1, unfailing, unreported, clock)
    speaker.attach(cast(PortAudio, SimpleNamespace()), Output(stream, "speaker", devices.room))

    synthesis = replace(_synthesis("alba"), reply_to="desk")
    speaker.syntheses.opened(synthesis)
    receipt = ReadbackReceipt()
    await speaker.write_transport_frame(SpeakingIn(synthesis, receipt))
    await devices.tts(LOUD, at=1)
    await devices.tts(LOUD, at=1)
    assert device.take(latency=0.125)[0] == LOUD
    clock.advance_to(1.02)
    assert device.take(latency=0.125)[0] == LOUD
    last_word = clock.at + 0.125 + 0.020
    await devices.clock.scheduled(last_word)
    started: asyncio.Future[None] = asyncio.Future()

    async def finish() -> None:
        started.set_result(None)
        await speaker.write_transport_frame(Ended(synthesis, Made(synthesis, 0.04, 0.04, None)))

    finishing: Coroutine[object, object, None] = finish()
    sender = asyncio.create_task(finishing)
    await started
    clock.advance_to(last_word - 0.001)
    assert not receipt.played
    clock.advance_to(last_word)
    await sender
    assert receipt.played


@pytest.mark.parametrize("detach", [False, True], ids=["playing", "device-detaches"])
async def test_the_device_can_prove_a_finished_line_before_the_sender_handles_ended(devices: Rig, detach: bool) -> None:
    speaker, clock, device = devices.speaker, devices.clock, Device(devices.clock)
    await speaker.let_go(speaker.detach())
    stream = Playout(device.open, devices.room, 16000, 1, unfailing, unreported, clock)
    speaker.attach(cast(PortAudio, SimpleNamespace()), Output(stream, "speaker", devices.room))

    synthesis = replace(_synthesis("alba"), reply_to="desk")
    speaker.syntheses.opened(synthesis)
    receipt = PlaybackReceipt()
    synthesis.audio_made.seconds = 0.04
    await speaker.write_transport_frame(SpeakingIn(synthesis, receipt))
    await devices.tts(LOUD, at=1)
    assert device.take(latency=0.125)[0] == LOUD
    await clock.scheduled(1.145)
    clock.advance_to(1.145)
    assert not receipt.played_now()

    await devices.tts(LOUD, at=1.145)
    assert device.take(latency=0.125)[0] == LOUD
    last = clock.at + 0.125 + 0.020
    await clock.scheduled(last)
    clock.advance_to(last)
    assert not receipt.played
    # Neither the sender's Ended frame nor the timer's loop callback has run.
    if detach:
        speaker.desk_detached()
    assert receipt.played_now()
    await speaker.write_transport_frame(Ended(synthesis, Made(synthesis, 0.04, 0.04, None)))


async def test_detaching_keeps_a_finished_dac_receipt_while_the_final_writer_is_held(
    devices: Rig, monkeypatch: pytest.MonkeyPatch,
) -> None:
    speaker, clock, device = devices.speaker, devices.clock, Device(devices.clock)
    await speaker.let_go(speaker.detach())
    stream = Playout(device.open, devices.room, 16000, 1, unfailing, unreported, clock)
    speaker.attach(cast(PortAudio, SimpleNamespace()), Output(stream, "speaker", devices.room))
    attached = speaker.opened
    assert attached is not None

    written: asyncio.Future[None] = asyncio.Future()
    release: asyncio.Future[None] = asyncio.Future()
    settles = attached.writes.settles

    def held[T](work: Callable[[], T]) -> asyncio.Future[T]:
        done = settles(work)

        async def reply() -> T:
            result = await done
            written.set_result(None)
            await release
            return result

        pending: Awaitable[T] = reply()
        return asyncio.ensure_future(pending)

    monkeypatch.setattr(attached.writes, "settles", held)
    synthesis = replace(_synthesis("alba"), reply_to="desk")
    synthesis.audio_made.seconds = 0.02
    speaker.syntheses.opened(synthesis)
    receipt = PlaybackReceipt()
    await speaker.write_transport_frame(SpeakingIn(synthesis, receipt))

    async def send() -> None:
        await devices.tts(LOUD, at=1)

    sending: Awaitable[None] = send()
    writer = asyncio.ensure_future(sending)
    await written
    assert device.take(latency=0.125)[0] == LOUD
    last = clock.at + 0.125 + 0.020
    await clock.scheduled(last)
    clock.advance_to(last)
    assert not receipt.played
    detached = speaker.detach()
    release.set_result(None)
    await writer
    assert receipt.played
    await speaker.write_transport_frame(Ended(synthesis, Made(synthesis, 0.01, 0.02, None)))
    await speaker.let_go(detached)


@pytest.mark.parametrize("unfinished_chunk", [False, True])
async def test_interruption_accounts_for_dac_completion_before_notification(
    devices: Rig, unfinished_chunk: bool
) -> None:
    speaker, clock, device = devices.speaker, devices.clock, Device(devices.clock)
    await speaker.let_go(speaker.detach())
    reports: list[Taken] = []
    stream = Playout(device.open, devices.room, 16000, 1, unfailing, reports.append, clock)
    speaker.attach(cast(PortAudio, SimpleNamespace()), Output(stream, "speaker", devices.room))

    synthesis = replace(_synthesis("alba"), reply_to="desk")
    speaker.syntheses.opened(synthesis)
    receipt = ReadbackReceipt()
    await speaker.push_frame(BotStartedSpeakingFrame())
    await speaker.write_transport_frame(SpeakingIn(synthesis, receipt))
    await devices.tts(LOUD, at=1)
    if unfinished_chunk:
        await devices.tts(LOUD, at=1)
    assert device.take()[0] == LOUD
    clock.advance_to(1.021)
    # Do not yield to the loop between the device's last sample and the cut.
    await speaker.push_frame(InterruptionFrame())
    made = 0.04 if unfinished_chunk else 0.02
    end = Ended(synthesis, Made(synthesis, 0.01, made, None))
    await speaker.write_transport_frame(end)
    await devices.written()
    assert device.take()[0] == SILENCE
    assert receipt.played is not unfinished_chunk
    assert [piece for report in reports for piece in report.pieces] == [(synthesis, 0.020)]
    assert [marker for report in reports for marker in report.ends] == [end]


async def test_a_readback_on_a_removed_speaker_cannot_confirm_on_the_next_one(devices: Rig) -> None:
    speaker = devices.speaker
    synthesis = replace(_synthesis("alba"), reply_to="desk")
    speaker.syntheses.opened(synthesis)
    receipt = ReadbackReceipt()
    devices.stream.played_at = 3.0
    await speaker.write_transport_frame(SpeakingIn(synthesis, receipt))
    await devices.tts(LOUD, at=1)
    await devices.clock.scheduled(3.0)
    await speaker.let_go(speaker.detach())
    devices.clock.advance_to(3.0)
    await speaker.write_transport_frame(Ended(synthesis, Made(synthesis, 0.02, 0.02, None)))
    assert not receipt.played


async def test_output_mute_discards_device_and_writer_queues_without_replaying_a_partial_question(devices: Rig) -> None:
    audio, speaker, clock = devices.transport, devices.speaker, devices.clock
    await speaker.let_go(speaker.detach())
    device, reports = Device(clock), list[Taken]()
    stream = Playout(device.open, devices.room, 16000, 1, unfailing, reports.append, clock)
    speaker.attach(cast(PortAudio, SimpleNamespace()), Output(stream, "speaker", devices.room))
    speaker._sample_rate = 16000
    question = replace(_synthesis("alba", Own("Send this?")), reply_to="desk")
    receipt = ReadbackReceipt()
    shown: list[Synthesis | None] = []
    speaker.on_desk_sentence = shown.append
    speaker.on_desk_quiet = lambda: shown.append(None)
    async with speaker.spoken() as edges:
        await speaker.push_frame(BotStartedSpeakingFrame())
        assert isinstance(await anext(edges), HandsStartedSpeaking)
        speaker.syntheses.opened(question)
        await speaker.write_transport_frame(SpeakingIn(question, receipt))
        await devices.tts(LOUD, at=1)
        assert device.take()[0] == LOUD
        await devices.tts(LOUD, at=1.02)
        # [LAW:behavior-not-structure] The second chunk and first tone fill the device queue.
        # The next two tones can't fit. Unmute before the writer can catch up.
        assert speaker.cue(OPENED) == "desk"
        await devices.written()
        assert speaker.cue(OPENED) == "desk"
        assert speaker.cue(OPENED) == "desk"
        audio.mute_output(True)
        assert speaker.cue(OPENED) == "undelivered"
        audio.mute_output(False)
        await devices.tts(LOUD, at=1.04)
        end = Ended(question, Made(question, 0.01, 0.06, None))
        await speaker.write_transport_frame(end)
        await speaker.push_frame(BotStoppedSpeakingFrame())
        assert await anext(edges) == HandsStoppedSpeaking(1.04, "undelivered", ())
    await devices.written()
    assert not receipt.played_now()
    assert shown == [question, None]
    assert device.take()[0] == SILENCE
    assert [piece for report in reports for piece in report.pieces] == [(question, 0.02)]
    assert [marker for report in reports for marker in report.ends] == [end]
    await devices.play(CLEANED, at=1.1)
    assert device.take()[0] == CLEANED


@pytest.mark.parametrize("unmute_between_sentences", [False, True])
async def test_muted_desk_speech_is_readable_once_without_playback_or_follow_up(
    devices: Rig, unmute_between_sentences: bool,
) -> None:
    audio, speaker, clock = devices.transport, devices.speaker, devices.clock
    shown: list[Synthesis | None] = []
    speaker.on_desk_sentence = shown.append
    speaker.on_desk_quiet = lambda: shown.append(None)
    audio.mute_output(True)
    devices.floor_control.move("start", "push-to-talk")
    await devices.capture(at=1)
    assert devices.pushed == [CLEANED]
    devices.floor_control.end(devices.floor_control.gate.turn, "stop", "push-to-talk")
    first = replace(_synthesis("alba"), reply_to="desk", begun=begun(clock))
    queued = replace(_synthesis("alba", Own("Send this?")), reply_to="desk", begun=begun(clock))
    async with speaker.spoken() as edges:
        await speaker.push_frame(BotStartedSpeakingFrame())
        assert isinstance(await anext(edges), HandsStartedSpeaking)
        for sentence in (first, queued):
            receipt = PlaybackReceipt()
            speaker.syntheses.opened(sentence)
            await speaker.write_transport_frame(SpeakingIn(sentence, receipt))
            await devices.tts(LOUD, at=2)
            await devices.tts(LOUD, at=2)
            await speaker.write_transport_frame(Ended(sentence, Made(sentence, 0.01, 0.04, None)))
            assert not receipt.played_now()
            if unmute_between_sentences and sentence is first:
                audio.mute_output(False)
        await speaker.push_frame(BotStoppedSpeakingFrame())
        assert await anext(edges) == HandsStoppedSpeaking(2, "undelivered", ())
    assert shown == [first, queued, None]
    assert speaker.sounded_at is None
    assert devices.stream.written == []
    audio.mute_output(False)
    fresh = replace(first, begun=begun(clock))
    await speaker.write_transport_frame(SpeakingIn(fresh))
    await devices.tts(CLEANED, at=3)
    assert devices.stream.written == [CLEANED]


async def test_muting_the_mac_while_a_phone_takes_over_keeps_its_audio_and_receipt(devices: Rig) -> None:
    audio, speaker = devices.transport, devices.speaker
    speaker._sample_rate = 16000
    devices.stream.played_at = 4.0
    shown: list[Synthesis] = []
    speaker.on_desk_sentence = shown.append
    desk = _synthesis("alba")
    await speaker.write_transport_frame(SpeakingIn(desk))
    await devices.tts(CLEANED, at=1)
    await speaker.write_transport_frame(Ended(desk, Made(desk, 0.01, 0.02, None)))
    page = Page(devices.clock, devices.floor_control, lambda _: None)
    page.says("start")
    call = ClientCall("phone", "call")
    reply = replace(_synthesis("alba"), reply_to=call)
    speaker.syntheses.opened(reply)
    heard: list[bytes] = []

    async def playback(destination: ClientCall, pcm: bytes, rate: int) -> bool:
        assert destination == call
        assert rate == 16000
        heard.append(pcm)
        return True

    devices.phone.play_readback = playback
    devices.phone.drains_readback = lambda destination: destination == call
    receipt = ReadbackReceipt()
    await speaker.write_transport_frame(SpeakingIn(reply, receipt))
    audio.mute_mic(True)
    audio.mute_output(True)
    page.says(Pcm(LOUD))
    page.says("stop")
    await devices.tts(LOUD, at=2)
    await speaker.write_transport_frame(Ended(reply, Made(reply, 0.01, 0.02, None)))
    await devices.written()
    assert devices.pushed == [LOUD]
    assert receipt.played
    assert heard == [LOUD]
    assert shown == [desk]
    assert devices.stream.written == [CLEANED]


async def test_a_desk_cut_keeps_only_played_speech_and_preserves_the_cue_and_end(devices: Rig) -> None:
    speaker, clock = devices.speaker, devices.clock
    await speaker.let_go(speaker.detach())
    device, reports = Device(clock), list[Taken]()
    stream = Playout(device.open, devices.room, 16000, 1, unfailing, reports.append, clock)
    speaker.attach(cast(PortAudio, SimpleNamespace()), Output(stream, "speaker", devices.room))
    synthesis = replace(_synthesis("alba"), reply_to="desk")
    receipt = PlaybackReceipt()
    speaker.syntheses.opened(synthesis)
    await speaker.write_transport_frame(SpeakingIn(synthesis, receipt))
    await devices.tts(LOUD, at=1)
    await devices.tts(LOUD, at=1)
    assert device.take()[0] == LOUD
    stream.write(CLEANED, None)
    clock.advance(0.020)
    await speaker.push_frame(InterruptionFrame())
    # A write left on the serial writer arrives after the cut, before its end marker.
    stream.write(LOUD, synthesis)
    end = Ended(synthesis, Made(synthesis, 0.01, 0.06, None))
    await speaker.write_transport_frame(end)
    await devices.written()
    assert device.take()[0] == CLEANED
    assert device.take()[0] == SILENCE
    assert not receipt.played
    assert [piece for report in reports for piece in report.pieces] == [(synthesis, 0.020)]
    assert [marker for report in reports for marker in report.ends] == [end]
    assert [ref[0] for ref in devices.room.references] == [LOUD, CLEANED, SILENCE]
    # A new reply can play immediately.
    stream.write(LOUD, _synthesis("alba"))
    assert device.take()[0] == LOUD


async def test_an_uninterruptible_end_marker_does_not_confirm_a_truncated_readback(devices: Rig) -> None:
    synthesis = replace(_synthesis("alba"), reply_to="desk")
    receipt = ReadbackReceipt()
    devices.speaker.syntheses.opened(synthesis)
    await devices.speaker.write_transport_frame(SpeakingIn(synthesis, receipt))
    await devices.tts(LOUD, at=1)
    # The sender drops the second 20ms chunk on interruption and keeps Ended.
    await devices.speaker.write_transport_frame(Ended(synthesis, Made(synthesis, 0.01, 0.04, None)))
    assert not receipt.played


async def test_a_call_without_playback_receipts_cannot_authorize_a_draft(devices: Rig) -> None:
    call = ClientCall("old", "call")
    synthesis = replace(_synthesis("alba"), reply_to=call)
    receipt = ReadbackReceipt()

    def accepted(destination: ClientCall, audio: bytes) -> asyncio.Future[bool]:
        assert (destination, audio) == (call, LOUD)
        sent: asyncio.Future[bool] = asyncio.Future()
        sent.set_result(True)
        return sent

    devices.phone.play_for = accepted
    devices.speaker.syntheses.opened(synthesis)
    await devices.speaker.write_transport_frame(SpeakingIn(synthesis, receipt))
    await devices.tts(LOUD, at=1)
    await devices.speaker.write_transport_frame(Ended(synthesis, Made(synthesis, 0.01, 0.02, None)))
    assert not receipt.played


async def test_cancelled_last_segment_cannot_complete_a_phone_readback(devices: Rig) -> None:
    call = ClientCall("phone", "second")
    synthesis = replace(_synthesis("alba"), reply_to=call)
    receipt = ReadbackReceipt()
    devices.speaker._sample_rate = 16000
    last = asyncio.Event()
    acknowledgement: asyncio.Future[bool] = asyncio.Future()

    async def play(destination: ClientCall, pcm: bytes, rate: int) -> bool:
        assert destination == call
        assert len(pcm) == rate * 2
        if any(pcm):
            last.set()
            return await acknowledgement
        return True

    devices.phone.drains_readback = lambda destination: destination == call
    devices.phone.play_readback = play
    devices.speaker.syntheses.opened(synthesis)
    await devices.speaker.write_transport_frame(SpeakingIn(synthesis, receipt))
    await devices.tts(bytes(32000), at=1)
    class Writer(Protocol):
        def tts(self, audio: bytes, at: float) -> Awaitable[None]: ...

    writer: Writer = devices
    pending = asyncio.ensure_future(writer.tts(LOUD * 50, at=2))
    await last.wait()
    _ = pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    await devices.speaker.write_transport_frame(Ended(synthesis, Made(synthesis, 0.01, 2.0, None)))
    assert not receipt.played


@pytest.mark.parametrize(
    ("sentence", "elapsed", "heard"),
    [
        (0, -0.010, 0),  # No sound yet.
        (1, 0.010, 1),   # Halfway through the second sentence.
        (2, 0.019, 2),   # The last millisecond is missing.
        (2, 0.020, 3),   # The device finished before the trailing text frame reached Player.
        (2, 0.021, 3),   # The loop is late processing the device timer.
    ],
)
async def test_a_cut_uses_the_device_position_even_with_the_sender_still_waiting(
    devices: Rig, sentence: int, elapsed: float, heard: int
) -> None:
    speaker, clock, device = devices.speaker, devices.clock, Device(devices.clock)
    await speaker.let_go(speaker.detach())
    stream = Playout(device.open, devices.room, 16000, 1, unfailing, unreported, clock)
    speaker.attach(cast(PortAudio, SimpleNamespace()), Output(stream, "speaker", devices.room))

    player = Player(lambda _: None)
    lines = own("The parser changed.", "The tests passed.", "The build passed.")
    player.queued([line_frame(line, reply_to="desk") for line in lines])
    for line in lines[:sentence]:
        prior = spoken_line(line)
        prior.reply_to, prior.receipt = "desk", PlaybackReceipt(played=True)
        player.handed(prior)
        player.played(prior)
        player.played(ended(line.text))
    frame = spoken_line(lines[sentence])
    receipt = PlaybackReceipt()
    frame.reply_to, frame.receipt = "desk", receipt
    player.handed(frame)
    player.played(frame)

    synthesis = replace(_synthesis("alba"), reply_to="desk", text=lines[sentence].text)
    speaker.syntheses.opened(synthesis)
    await speaker.write_transport_frame(SpeakingIn(synthesis, frame.receipt))
    await devices.tts(LOUD, at=1)
    assert device.take(latency=0.125)[0] == LOUD
    onset = 1.125
    await devices.clock.scheduled(onset + 0.020)
    started: asyncio.Future[None] = asyncio.Future()

    async def finish() -> None:
        started.set_result(None)
        await speaker.write_transport_frame(Ended(synthesis, Made(synthesis, 0.01, 0.02, None)))

    finishing: Coroutine[object, object, None] = finish()
    sender = asyncio.create_task(finishing)
    await started
    cut = player.next_barge_in()
    at_cut: list[tuple[bool, bool]] = []

    def interrupt() -> None:
        at_cut.append((receipt.played, sender.done()))
        player.played(InterruptionFrame())

    # [LAW:no-ambient-temporal-coupling] Due timers run on the next loop step. At equal deadlines,
    # the device callback runs first and the cut runs before its waiting sender can resume.
    if elapsed > 0.020:
        # The interrupt reaches the output after the DAC deadline but before its timer runs.
        clock.advance_to(onset + elapsed)
        await speaker.push_frame(InterruptionFrame())
        interrupt()
    else:
        _ = clock.call_at(onset + elapsed, interrupt)
        clock.advance_to(onset + elapsed)
    assert (await cut)["desk"] == Bookmark(lines, heard)
    assert at_cut == [(heard == len(lines), False)]
    # The old device finishes while the next reply is on the way.
    side = spoken_line(Own("Shop is open."))
    side.reply_to = "desk"
    player.handed(side)
    clock.advance_to(max(clock.now(), onset + 0.020))
    await sender
    again = player.next_barge_in()
    player.played(InterruptionFrame())
    assert (await again)["desk"] == Bookmark((side.line,), 0)


async def test_a_cut_discards_buffered_phone_audio_before_its_end_marker(devices: Rig) -> None:
    call = ClientCall("phone", "first")
    speaker = devices.speaker
    speaker._sample_rate = 16000
    devices.phone.drains_readback = lambda destination: destination == call
    segments: list[bytes] = []

    async def send(destination: ClientCall, pcm: bytes, rate: int) -> bool:
        assert (destination, rate) == (call, 16000)
        segments.append(pcm)
        return True

    devices.phone.play_readback = send
    for turn in (1, 2):
        synthesis = replace(_synthesis("alba"), reply_to=call)
        receipt = PlaybackReceipt()
        speaker.syntheses.opened(synthesis)
        await speaker.write_transport_frame(SpeakingIn(synthesis, receipt))
        await devices.tts(LOUD * turn, at=turn)
        if turn == 1:
            await speaker.push_frame(InterruptionFrame())
        await speaker.write_transport_frame(Ended(synthesis, Made(synthesis, 0.01, 0.02 * turn, None)))
        assert receipt.played == (turn == 2)
    assert segments == [LOUD * 2]
