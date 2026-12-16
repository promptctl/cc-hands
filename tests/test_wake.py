"""The wake word: saying it opens a turn with no push-to-talk, end-of-turn detection closes it, and the detector hears the
room while hands speaks as while it is quiet."""

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Protocol, override

import pytest
from caches import SMART_TURN
from conftest import consuming, hearing_with, model_facts, patiently
from pipecat.audio.vad.vad_analyzer import VADState
from pipecat.frames.frames import Frame
from speech import silence, spoken
from test_clipowner import Scripted, rigged

from hands.clock import SYSTEM
from hands.fanout import Fanout
from hands.sessions.channel import Incoming
from hands.sessions.wide import WideEvent, begun, unit
from hands.voice.atdesk import apply_move
from hands.voice.desk import FollowUpWindowOpened, Made, ModeChanged, Served, Woken
from hands.voice.deskdriver import MAX_JUDGED_SILENCE_SECS, STOP_SECS, drive
from hands.voice.deskdriver import loaded as models_loaded
from hands.voice.floorcontrol import FloorControl, Move
from hands.voice.handsvoice import HandsVoice, RoomAudio
from hands.voice.listening import ListeningModes
from hands.voice.pushtotalk import KeyEvent
from hands.voice.turnlife import TurnMetrics, Verdict
from hands.voice.wake import SAMPLE_RATE, WakeWord, listening, loaded
from hands.voice.wakemodels import Files, WakeModels
from hands.voice.wakeword import HEY_HANDS, THRESHOLD, Word

# The speech models this module's outside tests load (tests/marks.py).
pytestmark = pytest.mark.loads(SMART_TURN)


class InputQueue(Protocol):
    def queue_frame(self, frame: Frame) -> Awaitable[None]: ...


class Resolutions(Protocol):
    def resolved(self, clip: int) -> Awaitable[None]: ...


def enqueue(worker: InputQueue) -> Callable[[Frame], Awaitable[None]]:
    return worker.queue_frame


class ScriptedEars:
    """Silero and Smart Turn as a script: each buffer names the detector's state, and every verdict is complete."""

    @property
    def pending_samples(self) -> int:
        return 0

    async def detect(self, audio: bytes) -> VADState:
        return {b"q": VADState.QUIET, b"S": VADState.SPEAKING, b"w": VADState.SPEAKING}[audio]

    async def finish_detection(self) -> VADState | None:
        return None

    def heard(self, audio: bytes, speech: bool) -> bool:
        return False

    async def judge(self) -> Verdict:
        return Verdict(
            complete=True,
            metrics=TurnMetrics(probability=0.9, inference_ms=40.0),
            trailing_silence_secs=STOP_SECS,
            judged_silence_secs=MAX_JUDGED_SILENCE_SECS,
        )

    def clear(self) -> None:
        pass

    def reset(self, *, after_wake: bool = False) -> None:
        pass


@asynccontextmanager
async def untapped(into: Callable[[KeyEvent], None]) -> AsyncGenerator[None]:
    yield


async def wake_word_mode() -> ListeningModes:
    # The run starts in wake word mode, which the desk listens in once its models are loaded.
    return ListeningModes("wake word")


class Serving:
    """What the desk does, served: each move it makes, and each listening mode it changes to, the audio heard once it is
    in wake word mode. Hands never speaks here, so no follow-up window opens."""

    def __init__(self) -> None:
        self.reached = asyncio.Event()
        self.made: list[Move] = []

    async def __call__(self, act: Served) -> None:
        match act:
            case Made(move=move):
                self.made.append(move)
            case ModeChanged():
                self.reached.set()
            case FollowUpWindowOpened():
                raise AssertionError(f"an follow-up window opened though hands never spoke: {act}")


async def test_the_wake_word_opens_turns_with_no_push_to_talk_and_off_stops_the_desk_listening() -> None:
    audio: asyncio.Queue[bytes] = asyncio.Queue()
    served = Serving()
    events: list[WideEvent] = []

    @asynccontextmanager
    async def overheard() -> AsyncGenerator[AsyncIterator[RoomAudio]]:
        async def buffers() -> AsyncIterator[RoomAudio]:
            await served.reached.wait()
            microphone: Incoming[bytes] = audio
            while True:
                samples = await microphone.get()
                yield RoomAudio(samples, SYSTEM.now())

        yield buffers()

    async def woken(heard: bytes, begun: bool) -> Woken | None:
        return Woken(SYSTEM.now(), over_hands=False, built_in=False) if heard == b"w" else None

    modes = await wake_word_mode()
    driving = asyncio.create_task(
        drive(
            SYSTEM,
            untapped,
            overheard,
            hearing_with(ScriptedEars(), woken),
            Fanout[HandsVoice]().subscribed,
            modes,
            served,
            events.append,
        )
    )
    # Talk in the room opens nothing; the wake word opens a turn, the pause after it ends nothing, and the verdict on
    # the stop after what was asked sends it; and again.
    for each in (b"S", b"q", b"w", b"q", b"S", b"q", b"S", b"q", b"w", b"q", b"S", b"q"):
        audio.put_nowait(each)
    async with asyncio.timeout(1.0):
        await patiently(lambda: len(served.made) >= 7, lambda: len(served.made))
    deafening = asyncio.create_task(modes.choose("off", "tool"))
    async with asyncio.timeout(1.0):
        await patiently(lambda: len(served.made) >= 8, lambda: len(served.made))
    assert await deafening == "wake word"
    driving.cancel()
    with pytest.raises(asyncio.CancelledError):
        await driving
    assert served.made == ["listen", "arm", "start", "stop", "arm", "start", "stop", "deafen"]
    desk = [event for event in events if event.event == "desk"]
    assert [
        (event.facts["listening_mode"], event.outcome, dict(event.counts)["start"], dict(event.counts)["by_wake_word"])
        for event in desk
    ] == [
        ("off", "ok", 0, 1),
        ("wake word", "ok", 2, 7),
        ("off", "cancelled", 0, 0),
    ]


class FakeWord(WakeWord):
    """The wake word's model as a script: it is sure of the wake word in any buffer that is not silence."""

    def __init__(self) -> None:
        self.heard: list[bytes] = []
        self.resets = 0

    @override
    def score(self, audio: bytes) -> float:
        self.heard.append(audio)
        return 0.0 if audio.count(0) == len(audio) else 0.9

    @override
    def reset(self) -> None:
        self.resets += 1


def test_the_detector_hears_the_room_while_hands_speaks_and_each_wake_says_whether_it_was_over_hands_on_the_macs_own_pair() -> (
    None
):
    word = FakeWord()
    # Whether hands' voice may be in the second the turn would keep, and whether the desk is on the Mac's own pair.
    now = [(True, False)]
    events: list[WideEvent] = []
    woken = listening(SYSTEM, word, lambda: now[0][0], lambda: now[0][1], events.append)

    async def heard() -> list[tuple[bool, bool] | None]:
        with unit("desk", events.append, begun(SYSTEM), ("wake_words",)):
            echoes: list[tuple[bool, bool] | None] = []
            for facts, audio in [
                ((True, False), b"\x01\x02" * 160),
                ((False, True), b"\x01\x02" * 160),
                ((True, True), b"\x01\x02" * 160),
                ((True, True), bytes(320)),
            ]:
                now[0] = facts
                wake = await woken(audio, False)
                echoes.append(None if wake is None else (wake.over_hands, wake.built_in))
            return echoes

    # Each wake says what the two facts were as it was heard, for the desk to take it by; silence is no wake at all.
    assert asyncio.run(heard()) == [(True, False), (False, True), (True, True), None]
    assert word.resets == 3
    hearings = [event for event in events if event.event == "desk.wake_word_heard"]
    assert [(event.facts["over_hands"], event.facts["built_in"]) for event in hearings] == [
        (True, False),
        (False, True),
        (True, True),
    ]
    assert dict(events[-1].counts) == {"wake_words": 3}
    assert {event.parent_id for event in hearings} == {events[-1].span_id}


async def files_of(models: Path, word: Word) -> Files:
    """The files `word` is heard with, from the models the run fetched."""
    return (await WakeModels(models, SYSTEM).ensured(word)).files


# "hands" said in passing, as people say it all the time, which the word is trained to ignore (docs/wake-word-training.md).
IN_PASSING = "I was washing my hands earlier, and the build was fine."


def said(asked: str) -> bytes:
    """What is `asked`, with a second of silence either side."""
    return silence(1.0) + spoken(asked) + silence(1.0)


def wakes(word: WakeWord, audio: bytes) -> bool:
    """Whether `word` wakes on `audio`, heard as the desk's microphone hands it over, 20 ms at a time."""
    word.reset()
    return any(word.score(audio[start : start + 640]) >= THRESHOLD for start in range(0, len(audio), 640))


@pytest.mark.outside
async def test_the_model_hands_ships_wakes_on_hey_hands_and_not_on_hands_said_in_passing_or_another_wake_phrase(
    models: Path,
) -> None:
    events: list[WideEvent] = []
    async with loaded(SYSTEM, SAMPLE_RATE, await files_of(models, HEY_HANDS), HEY_HANDS, events.append) as word:
        assert wakes(word, said("Hey Hands. What is the status of the build?"))
        assert not wakes(word, said(IN_PASSING))
        # The near miss its training was given most: its last word after another lead-in.
        assert not wakes(word, said("Okay Hands, what is the status of the build?"))
    assert [(event.event, event.outcome, model_facts(event)["phrase"]) for event in events] == [
        ("desk.wake_word_loaded", "ok", "Hey Hands")
    ]


@pytest.mark.outside
async def test_a_wake_word_the_user_trained_is_heard_with_their_model_wherever_they_keep_it(
    tmp_path: Path, models: Path
) -> None:
    # The shipped Hey Hands model stands in for one the user trained, under a name of their own.
    trained = tmp_path / "mine" / "hey_computer.onnx"
    trained.parent.mkdir()
    trained.write_bytes(HEY_HANDS.model.read_bytes())
    events: list[WideEvent] = []
    word_trained = Word("Hey Computer", trained)
    async with loaded(SYSTEM, SAMPLE_RATE, await files_of(models, word_trained), word_trained, events.append) as word:
        assert wakes(word, said("Hey Hands. What is the status of the build?"))
    assert [(event.facts["phrase"], event.facts["model"]) for event in events] == [("Hey Computer", str(trained))]


async def test_a_microphone_at_another_rate_is_refused_out_loud() -> None:
    events: list[WideEvent] = []
    with pytest.raises(ValueError, match="16000 Hz"):
        async with loaded(
            SYSTEM, 48_000, Files(Path("unread"), Path("unread"), Path("unread")), HEY_HANDS, events.append
        ):
            pass
    assert [(event.event, event.outcome) for event in events] == [("desk.wake_word_loaded", "failed")]


@pytest.mark.outside
@pytest.mark.parametrize(
    "asked",
    [
        "Hey Hands what is the status of the build",
        "Hey Hands, what is the status of the build?",
        "Hey Hands. [[slnc 1500]] What is the status of the build?",
        "Hey Hands stop",
        "Hey Hands what's running?",
        "Hey Hands. [[slnc 1500]] What's running?",
        "Hey Hands.",
    ],
)
async def test_what_is_asked_after_the_wake_word_is_judged_whether_asked_in_one_breath_or_after_a_pause(
    asked: str, models: Path
) -> None:
    """Silero, Smart Turn, and the wake word's model, real, on macOS's own voice: Smart Turn's verdict on what was asked
    sends the turn, not the silence after it, and not the pause after the wake word."""
    audio = said(asked) + silence(4.0)
    floor = FloorControl(SYSTEM, lambda _: None)
    transcriber = Scripted(["request"])
    drained: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    remaining = len(audio)
    modes = await wake_word_mode()

    def commit(made: Made) -> tuple[Move, ...]:
        return apply_move(floor, made)

    served = Serving()
    events: list[WideEvent] = []

    @asynccontextmanager
    async def overheard() -> AsyncGenerator[AsyncIterator[RoomAudio]]:
        async def buffers() -> AsyncIterator[RoomAudio]:
            await served.reached.wait()
            for start in range(0, len(audio), 640):
                yield RoomAudio(audio[start : start + 640], SYSTEM.now())
            await asyncio.Event().wait()

        yield buffers()

    async with (
        rigged(transcriber) as rig,
        consuming(floor, enqueue(rig.run.worker)),
        models_loaded(SYSTEM, SAMPLE_RATE, events.append, "desk.loaded") as turn_detector,
        loaded(SYSTEM, SAMPLE_RATE, await files_of(models, HEY_HANDS), HEY_HANDS, events.append) as word,
    ):
        detect = listening(SYSTEM, word, lambda: False, lambda: False, events.append)

        def capture(samples: bytes, begun: bool) -> Awaitable[Woken | None]:
            nonlocal remaining
            remaining -= len(samples)
            if not remaining:
                drained.set_result(None)
            _ = floor.captured("desk", samples, samples, None, SAMPLE_RATE, 1)
            return detect(samples, begun)

        driving = asyncio.create_task(
            drive(
                SYSTEM,
                untapped,
                overheard,
                hearing_with(turn_detector, capture),
                Fanout[HandsVoice]().subscribed,
                modes,
                served,
                events.append,
                commit=commit,
            )
        )
        try:
            await drained
            if asked != "Hey Hands.":
                assert floor.gate.ended == ("sent",)
                resolved: Resolutions = rig.seen
                await resolved.resolved(1)
                assert rig.seen.ends == [("sent", 1)]
        finally:
            _ = driving.cancel()
            with pytest.raises(asyncio.CancelledError):
                await driving
    if asked == "Hey Hands.":
        assert served.made == ["listen", "arm", "start"]
        assert not transcriber.given
        assert not any(event.event == "desk.judged" for event in events)
        return
    [clip] = transcriber.given
    assert spoken(asked) in clip.cancelled
    assert served.made == ["listen", "arm", "start", "stop"]
    # The verdict before the silence it spared: a turn that ended on silence was judged incomplete, by the probability
    # its facts carry.
    judged = [event.facts for event in events if event.event == "desk.judged"]
    assert [facts["complete"] for facts in judged] == [True], judged
    [desk] = [event for event in events if event.event == "desk" and event.facts["listening_mode"] == "wake word"]
    assert dict(desk.counts)["ended_on_silence"] == 0
