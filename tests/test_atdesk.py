"""The desk served as the daemon serves it: push-to-talk's events through the tap's own handling, the gate, the listening mode's
owner and the brain's tools, the speaker's cues, and Silero, Smart Turn, and the wake word's model, real, on macOS's own
voice. macOS's event tap, the microphone's device, and the speaker's device are stood in for."""

import asyncio
import threading
import time
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager, nullcontext
from functools import partial
from pathlib import Path

import pytest
from caches import SMART_TURN
from conftest import patiently
from speech import silence, spoken

from hands.clock import SYSTEM, Clock
from hands.fanout import Fanout
from hands.sessions.audit import Entry, Played
from hands.sessions.channel import Incoming
from hands.sessions.wide import WideEvent
from hands.voice.atdesk import serve_desk
from hands.voice.cues import CONVERSATION, FOLLOW_UP_WINDOW, OFF, WAKE_WORD, Cue
from hands.voice.floorcontrol import FloorControl, Move
from hands.voice.handsvoice import HandsStoppedSpeaking, HandsVoice, RoomAudio
from hands.voice.keys import tapped
from hands.voice.listening import ListeningModes
from hands.voice.pushtotalk import (
    LONG_PRESS_SECONDS,
    CommandPressed,
    CommandReleased,
    KeyEvent,
    OtherInput,
    Pressed,
    Released,
)
from hands.voice.tools import listening_tools
from hands.voice.wake import SAMPLE_RATE
from hands.voice.wakemodels import WakeModels
from hands.voice.wakeword import HEY_HANDS, Unheard, Word

pytestmark = [pytest.mark.outside, pytest.mark.loads(SMART_TURN)]

# Twenty milliseconds of the desk's microphone, as it hands audio over.
BUFFER = 640

# The units of work the desk loads its models in, Silero's and Smart Turn's, and the wake word's.
LOADS = {"desk.loaded", "desk.wake_word_loaded"}


class Speaker:
    """The speaker attached: it keeps each cue played, and tells hands' speech starting and stopping as the test says it."""

    def __init__(self) -> None:
        self.cues: list[Cue] = []
        self.speech: Fanout[HandsVoice] = Fanout()

    def cue(self, cue: Cue) -> Played:
        self.cues.append(cue)
        return "desk"

    def spoken(self) -> AbstractAsyncContextManager[AsyncIterator[HandsVoice]]:
        return self.speech.subscribed()


class Microphone:
    """The desk's microphone, heard from a queue the test fills, in the buffers the real one hands over."""

    sample_rate = SAMPLE_RATE

    def __init__(self) -> None:
        self.audio: asyncio.Queue[bytes] = asyncio.Queue()

    def watching(self, _changed: Callable[[bool], None]) -> nullcontext[None]:
        return nullcontext()

    @asynccontextmanager
    async def overheard(self) -> AsyncGenerator[AsyncIterator[RoomAudio]]:
        async def buffers() -> AsyncIterator[RoomAudio]:
            microphone: Incoming[bytes] = self.audio
            while True:
                samples = await microphone.get()
                yield RoomAudio(samples, SYSTEM.now())

        yield buffers()

    def say(self, audio: bytes) -> None:
        for start in range(0, len(audio), BUFFER):
            self.audio.put_nowait(audio[start : start + BUFFER].ljust(BUFFER, b"\0"))


class Keyboard:
    """macOS's event tap, stood in for: each key the test presses is heard on a thread of its own, as the tap hears it."""

    def __init__(self) -> None:
        self._heard: Callable[[KeyEvent], None] | None = None

    @property
    def listening(self) -> bool:
        return self._heard is not None

    def tap(self, _clock: Clock, heard: Callable[[KeyEvent], None]) -> Callable[[], None]:
        self._heard = heard
        return lambda: None

    def tapped(self, clock: Clock, into: Callable[[KeyEvent], None]) -> AbstractAsyncContextManager[None]:
        return tapped(clock, into, self.tap)

    def press(self, *events: KeyEvent) -> None:
        heard = self._heard
        assert heard is not None, "the desk reads the floor_control from the start"
        for event in events:
            thread = threading.Thread(target=heard, args=(event,))
            thread.start()
            thread.join()

    def triple_tap(self, command: bool) -> None:
        for _ in range(3):
            self.press(
                *(
                    (CommandPressed(time.monotonic()), CommandReleased(time.monotonic()))
                    if command
                    else (Pressed(time.monotonic()), Released())
                )
            )


async def test_the_desk_served_talks_by_push_to_talk_switches_by_taps_and_tools_and_hears_in_each_listening_mode(
    models: Path,
) -> None:
    events: list[WideEvent] = []
    entries: list[Entry] = []
    floor_control, modes, speaker, microphone, keyboard = (
        FloorControl(SYSTEM, entries.append),
        ListeningModes("off"),
        Speaker(),
        Microphone(),
        Keyboard(),
    )
    taken: list[Move] = []
    beats: list[None] = []

    async def took(move: Move) -> None:
        taken.append(move)

    # Once each of the desk's loads is in, it hears with them; one that failed ends the desk, which ends any wait.
    ready = asyncio.Event()

    def record(event: WideEvent) -> None:
        events.append(event)
        if {each.event for each in events if each.outcome == "ok"} >= LOADS:
            ready.set()

    ask = "create a ticket to read session history."
    off, wake, conversation, deaf = map(spoken, [ask, "Hey Hands. What is the status of the build?", ask, ask])

    said, choose = listening_tools(modes, lambda: None, HEY_HANDS)
    # Whether hands' voice is in what a turn would keep, and the desk is on the Mac's own microphone and speakers.
    echoed = [False]
    serving = asyncio.create_task(
        serve_desk(
            floor_control=floor_control,
            modes=modes,
            tapped=keyboard.tapped,
            microphone=microphone,
            speaker=lambda: speaker,
            over_hands=lambda: echoed[0],
            built_in=lambda: echoed[0],
            models=WakeModels(models, SYSTEM),
            word=HEY_HANDS,
            taken=took,
            beat=partial(beats.append, None),
            record=record,
            clock=SYSTEM,
        )
    )

    async def alongside(waiting: Awaitable[object]) -> None:
        """`waiting`, beside the desk: a desk that ended is the failure itself, raised, never a wait that runs out on it."""
        waited = asyncio.ensure_future(waiting)
        await asyncio.wait([serving, waited], return_when=asyncio.FIRST_COMPLETED)
        if serving.done():
            waited.cancel()
            # Waited out as it ends, so the desk's failure is raised alone, with no wait left pending beside it.
            await asyncio.wait([waited])
            serving.result()
            raise AssertionError("the desk ended while the test was waiting on it")
        await waited

    async def until(done: Callable[[], bool]) -> None:
        await alongside(patiently(done, lambda: (len(taken), len(speaker.cues), microphone.audio.qsize(), len(events))))

    async def settled() -> None:
        # The desk steps a choice only once everything queued before it is stepped, so a choice of the listening mode it is in
        # returns once every buffer and key heard so far has been stepped.
        await until(lambda: microphone.audio.empty())
        assert await modes.choose(modes.mode, "tool") == modes.mode

    # The desk loads its models as it starts, which moves nothing `until` can watch, the first MLX load in the process
    # longest: so the first wait is for them, bounded by the run's timeout alone.
    await alongside(ready.wait())
    await until(lambda: keyboard.listening)

    # Off: the room opens nothing, and Right Shift held alone talks, opened once it is held long enough.
    microphone.say(off + silence(3.0))
    keyboard.press(Pressed(time.monotonic()))
    await until(lambda: "start" in taken)
    keyboard.press(Released())
    await until(lambda: taken[-1] == "stop")
    assert taken == ["arm", "start", "stop"]
    await settled()
    assert taken == ["arm", "start", "stop"]
    assert floor_control.gate.state == "up"

    # Right Shift typing a capital opens nothing.
    keyboard.press(Pressed(time.monotonic()), OtherInput())
    # Held past LONG_PRESS_SECONDS, so its LongPressed has been told: still nothing opens.
    await asyncio.sleep(LONG_PRESS_SECONDS * 2)
    await settled()
    assert taken[3:] == ["arm", "disarm"]
    keyboard.press(Released())
    await settled()
    assert taken[3:] == ["arm", "disarm"]

    # Right Command's triple tap: the wake word, cued, the mode its owner and the tool say, and the desk listening.
    keyboard.triple_tap(command=True)
    await until(lambda: modes.mode == "wake word")
    assert speaker.cues == [WAKE_WORD]
    assert floor_control.gate.state == "listening"
    assert str((await said.body())["readback"]).startswith("Say Hey Hands")
    await settled()
    del taken[:]

    # On the Mac's own microphone and speakers, the wake word over hands' voice may be hands' own: it opens nothing.
    echoed[0] = True
    microphone.say(silence(0.5) + wake + silence(1.0))
    await settled()
    assert taken == []
    hearings = [
        (event.facts["over_hands"], event.facts["built_in"])
        for event in events
        if event.event == "desk.wake_word_heard"
    ]
    assert hearings == [(True, True)]
    echoed[0] = False

    # Said, the wake word opens a turn, and Smart Turn's verdict on what was asked sends it.
    microphone.say(silence(0.5) + wake + silence(4.0))
    await until(lambda: "stop" in taken)
    assert taken[:3] == ["arm", "start", "stop"]

    # The tool chooses conversation mode as a tap does, and is answered with the listening mode the desk was in.
    await settled()
    chosen = await choose.body(mode="conversation")
    assert chosen["was"] == "wake word"
    # The choice is answered as it is dequeued, before its step cues it.
    await until(lambda: len(speaker.cues) == 2)
    assert speaker.cues == [WAKE_WORD, CONVERSATION]
    assert modes.mode == "conversation"
    assert (await said.body())["mode"] == "conversation"
    await settled()
    del taken[:]

    # In conversation mode, speech alone opens a turn, and its end sends it.
    microphone.say(silence(0.5) + conversation + silence(4.0))
    await until(lambda: "stop" in taken)
    assert "start" in taken
    assert taken.index("start") < taken.index("stop")

    # Right Shift's triple tap from conversation mode: off, cued, and the desk deaf to the room again.
    await settled()
    keyboard.triple_tap(command=False)
    await until(lambda: modes.mode == "off")
    assert speaker.cues == [WAKE_WORD, CONVERSATION, OFF]
    assert floor_control.gate.state == "up"
    await settled()
    del taken[:]
    microphone.say(deaf + silence(3.0))
    await settled()
    assert taken == []

    # Hands stops speaking at the desk: off, the window's cue plays, the room is heard, and the follow-up said in it is a turn
    # Smart Turn sends, after which the desk is deaf again.
    speaker.speech.publish(HandsStoppedSpeaking(SYSTEM.now(), "desk"))
    await until(lambda: speaker.cues[-1] == FOLLOW_UP_WINDOW)
    microphone.say(silence(0.5) + conversation + silence(4.0))
    await until(lambda: "deafen" in taken)
    assert taken == ["listen", "arm", "start", "stop", "deafen"]

    serving.cancel()
    with pytest.raises(asyncio.CancelledError):
        await serving
    assert len(beats) == 3, "each change of listening mode is beaten, so the indicator reads it at once"
    fetched = [event for event in events if event.event == "desk.fetched"]
    # Changing modes reused the models without downloading or replacing any.
    assert [(event.outcome, event.facts["fetched"], event.facts["replaced"]) for event in fetched] == [("ok", "", "")]
    changed = [
        (event.facts["was"], event.facts["now"], event.facts["by"])
        for event in events
        if event.event == "desk.mode_changed"
    ]
    assert changed == [
        ("off", "wake word", "tap"),
        ("wake word", "conversation", "tool"),
        ("conversation", "off", "tap"),
    ]


async def test_a_missing_word_stops_before_readiness_and_names_the_model(tmp_path: Path) -> None:
    modes = ListeningModes("wake word")
    ready = asyncio.Event()
    floor = FloorControl(SYSTEM, lambda _: None)

    def taken(move: Move) -> Awaitable[None]:
        raise AssertionError(move)

    with pytest.raises(ExceptionGroup) as failed:
        await serve_desk(
            floor_control=floor, modes=modes, tapped=Keyboard().tapped, microphone=Microphone(), speaker=Speaker,
            over_hands=lambda: False, built_in=lambda: False, models=WakeModels(tmp_path, SYSTEM),
            word=Word("Hey Computer", tmp_path / "missing.onnx"), taken=taken, beat=ready.set, record=lambda _: None,
            ready=ready.set, clock=SYSTEM,
        )
    [error] = failed.value.exceptions
    assert isinstance(error, Unheard)
    assert "missing.onnx" in str(error)
    assert not ready.is_set()
    assert modes.mode == "off"
    assert not floor.gate.turn_open
