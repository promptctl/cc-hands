"""The desk's driver in conversation mode: a triple tap turns it on, the user's voice opens each turn, end-of-turn detection closes it,
and another triple tap turns it off."""

import asyncio
import threading
import weakref
from array import array
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Coroutine, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Literal, override

import numpy as np
import numpy.typing as npt
import pytest
from conftest import ScriptedEars, clock_smart_turn, hearing_with, settled
from pipecat.audio.turn.base_turn_analyzer import EndOfTurnState
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.vad_analyzer import VADState
from speech import RATE
from test_draft_review import BILL, QUESTION, SHOP, Conversation
from test_draft_review import call as draft_call
from test_draft_review import start as start_conversation

from hands.clock import Clock
from hands.fanout import Fanout
from hands.sessions.audit import Played as CuePlayed
from hands.sessions.wide import WideEvent
from hands.virtualclock import VirtualClock
from hands.voice import atdesk, deskdriver, turnlife, voiceturn
from hands.voice.atdesk import apply_move, serve_desk
from hands.voice.clips import Trigger, buffer
from hands.voice.desk import (
    FOLLOW_UP_WINDOW_SECONDS,
    FollowUpWindowOpened,
    FollowUpWindowOver,
    InputChanged,
    Made,
    ModeChanged,
    Served,
    Woken,
)
from hands.voice.deskdriver import (
    MAX_JUDGED_SILENCE_SECS,
    STOP_SECS,
    DetectorFrames,
    Models,
    TrimmingSmartTurn,
    WakeWordDetector,
    drive,
)
from hands.voice.cues import Cue
from hands.voice.floorcontrol import FloorControl, Move
from hands.voice.handsvoice import DeskQuiet, HandsStartedSpeaking, HandsStoppedSpeaking, HandsVoice, RoomAudio
from hands.voice.listening import ListeningMode, ListeningModes, ModeChoice, WakeUnavailable
from hands.voice.mlxthread import OnMLX
from hands.voice.pinnedfile import Unserved
from hands.voice.pushtotalk import (
    CommandPressed,
    CommandReleased,
    KeyEvent,
    LongPressed,
    Pressed,
    Released,
    TapInterrupted,
)
from hands.voice.turnlife import TurnDetector
from hands.voice.wake import WakeWord, listening
from hands.voice.wakemodels import Ensured, Files
from hands.voice.wakeword import Unheard, Word

# Right Shift's triple tap: what turns conversation mode on, and what turns it off.
TAP: tuple[KeyEvent, ...] = tuple(e for i in range(3) for e in (Pressed(1.0 + i / 10), Released()))
# What the gate is handed for the taps themselves: each press arms the microphone and its release disarms it.
TAPPED: list[Move] = ["arm", "disarm", "arm", "disarm", "arm"]


class Rig:
    """The desk's driver with a fake event tap and a fake microphone."""

    def __init__(self, verdicts: Sequence[bool], mode: ListeningMode = "off") -> None:
        self.turn_detector = ScriptedEars(verdicts)
        self.keys: list[Callable[[KeyEvent | InputChanged], None]] = []
        # Set once the event tap is tapped, so a test waits on the tap rather than on time passing.
        self.key_tapped = asyncio.Event()
        self.hearing = False
        self.audio: asyncio.Queue[RoomAudio] = asyncio.Queue()
        self.made: list[Move] = []
        self.made_by: list[Made] = []
        self.modes: list[ModeChanged] = []
        # The one owner of the listening mode, which the run starts in `mode`.
        self.owner = ListeningModes(mode)
        self.events: list[WideEvent] = []
        self.clock = VirtualClock()
        # Told each time the driver makes a move or takes a buffer, so a test waits on what it did, not on time passing.
        self.changed = asyncio.Condition()
        # Set as the driver begins to load the models held, and by a test to have them loaded.
        self.loading, self.loaded = asyncio.Event(), asyncio.Event()
        # Hands' voice, as the speaker tells it, and set once the driver listens to it.
        self.speech: Fanout[HandsVoice] = Fanout()
        self.telling = asyncio.Event()
        self.windows: list[FollowUpWindowOpened] = []

    async def _told(self) -> None:
        async with self.changed:
            self.changed.notify_all()

    async def until(self, done: Callable[[], bool]) -> None:
        async with self.changed:
            await self.changed.wait_for(done)

    @asynccontextmanager
    async def tapped(self, into: Callable[[KeyEvent | InputChanged], None]) -> AsyncGenerator[None]:
        self.keys.append(into)
        self.key_tapped.set()
        try:
            yield
        finally:
            self.keys.remove(into)

    @asynccontextmanager
    async def overheard(self) -> AsyncGenerator[AsyncIterator[RoomAudio]]:
        async def buffers() -> AsyncIterator[RoomAudio]:
            while True:
                each = await self.audio.get()
                await self._told()
                yield each

        self.hearing = True
        try:
            yield buffers()
        finally:
            self.hearing = False

    async def served(self, act: Served) -> None:
        match act:
            case Made():
                self.made_by.append(act)
                self.made.append(act.move)
            case ModeChanged():
                self.modes.append(act)
            case FollowUpWindowOpened():
                self.windows.append(act)
        await self._told()

    @asynccontextmanager
    async def spoken(self) -> AsyncGenerator[AsyncIterator[HandsVoice]]:
        async with self.speech.subscribed() as edges:
            self.telling.set()
            yield edges

    async def say(self, edge: HandsVoice) -> None:
        """Tell the driver of hands' voice, once it listens: the speaker tells only those listening as it speaks."""
        await self.telling.wait()
        self.speech.publish(edge)

    @asynccontextmanager
    async def held(self) -> AsyncGenerator[tuple[TurnDetector, WakeWordDetector]]:
        """The models, loaded once the test sets `loaded`."""
        self.loading.set()
        await self.loaded.wait()
        yield self.turn_detector, unwoken

    def start(
        self, turn_detector: TurnDetector | None = None, *, floor: FloorControl | None = None,
        woken: WakeWordDetector | None = None,
    ) -> asyncio.Task[None]:
        def commit(act: Made) -> tuple[Move, ...]:
            return (act.move,) if floor is None else apply_move(floor, act)

        return asyncio.create_task(
            drive(
                self.clock,
                self.tapped,
                self.overheard,
                hearing_with(turn_detector or self.turn_detector, woken or unwoken),
                self.spoken,
                self.owner,
                self.served,
                self.events.append,
                commit=commit,
            )
        )

    async def start_loading(self) -> asyncio.Task[None]:
        """The driver, its models loading until the test sets `loaded`, once it has stepped the start's mode."""
        driving = asyncio.create_task(
            drive(
                self.clock,
                self.tapped,
                self.overheard,
                self.held,
                self.spoken,
                self.owner,
                self.served,
                self.events.append,
            )
        )
        # The start's mode is stepped before the driver first waits, and so before the models begin to load.
        await self.loading.wait()
        return driving

    def tap_command(self, start: float) -> None:
        for index in range(3):
            at = start + index / 10
            self.keys[0](CommandPressed(at))
            self.keys[0](CommandReleased(at + 0.05))

    async def tap(self) -> None:
        await self.key_tapped.wait()
        for event in TAP:
            self.keys[0](event)

    async def choose(self, mode: ListeningMode) -> ListeningMode:
        """Choose `mode` as the tool does, and get back the mode the driver stepped it from."""
        choice: ModeChoice = await self.owner.choose(mode, "tool")
        return choice.was

    async def hear(self, *audio: bytes) -> None:
        for each in audio:
            self.audio.put_nowait(RoomAudio(each, self.clock.now()))

    async def settle(self, made: int) -> None:
        await self.until(lambda: len(self.made) >= made)
        for _ in range(20):
            await asyncio.sleep(0)

    async def drained(self) -> None:
        await self.until(lambda: not self.audio.qsize())


async def unwoken(audio: bytes, begun: bool) -> Woken | None:
    return None


async def stopped(driving: asyncio.Task[None]) -> None:
    driving.cancel()
    with pytest.raises(asyncio.CancelledError):
        await driving


@pytest.mark.parametrize(("start", "missing"), [("off", True), ("wake word", False)])
async def test_wake_load_failure_leaves_the_desk_usable_and_a_restart_can_recover(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, start: ListeningMode, missing: bool,
) -> None:
    word = Word("Hey Computer", tmp_path / "custom.onnx")
    restored = False
    shortcut_refusal: asyncio.Future[WakeUnavailable] = asyncio.get_running_loop().create_future()

    class FilesAtDesk:
        async def ensured(self, word: Word) -> Ensured:
            if missing and not restored:
                raise Unserved(f"no wake word model at {word.model}", transient=False)
            return Ensured(Files(word.model, word.model, word.model), {})

    class Detector:
        def score(self, audio: bytes) -> float:
            return 1.0 if audio == b"q" else 0.0

        def reset(self) -> None:
            pass

    def load_wake(files: Files) -> Detector:
        if not restored:
            raise Unheard(f"the wake word model at {files.word} cannot be loaded")
        return Detector()

    async def start_desk(rig: Rig, floor: FloorControl) -> asyncio.Task[None]:
        ready: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        class Devices:
            sample_rate = RATE

            def watching(self, _changed: Callable[[bool], None]) -> nullcontext[None]:
                return nullcontext()

            def overheard(self) -> AbstractAsyncContextManager[AsyncIterator[RoomAudio]]:
                return rig.overheard()

            def spoken(self) -> AbstractAsyncContextManager[AsyncIterator[HandsVoice]]:
                return rig.spoken()

            def cue(self, cue: Cue) -> CuePlayed:
                _ = cue
                return "desk"

        @asynccontextmanager
        async def load_turn_models(
            _clock: Clock, _rate: int, _record: Callable[[WideEvent], None], _name: str,
        ) -> AsyncGenerator[TurnDetector]:
            yield rig.turn_detector

        def tapping(_clock: Clock, into: Callable[[KeyEvent], None]) -> AbstractAsyncContextManager[None]:
            def heard(event: KeyEvent | InputChanged) -> None:
                if not isinstance(event, InputChanged):
                    into(event)

            return rig.tapped(heard)

        def took(move: Move) -> Awaitable[None]:
            rig.made.append(move)
            done: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            done.set_result(None)
            return done

        async def wake_refused(unavailable: WakeUnavailable) -> None:
            shortcut_refusal.set_result(unavailable)

        monkeypatch.setattr(atdesk, "loaded", load_turn_models)

        async def serving() -> None:
            await serve_desk(
                floor_control=floor, modes=rig.owner, tapped=tapping,
                microphone=Devices(), speaker=Devices, models=FilesAtDesk(), word=word, taken=took,
                wake_refused=wake_refused,
                beat=lambda: None, record=rig.events.append, clock=rig.clock, ready=lambda: ready.set_result(None),
            )

        run: Coroutine[object, object, None] = serving()
        driving = asyncio.create_task(run)
        await asyncio.wait((ready, driving), return_when=asyncio.FIRST_COMPLETED)
        if driving.done():
            driving.result()
            raise AssertionError("the desk stopped before it was ready")
        return driving

    monkeypatch.setattr(atdesk.wake, "WakeWord", load_wake)
    rig = Rig([True], start)
    floor = FloorControl(rig.clock, lambda _: None)
    driving = await start_desk(rig, floor)
    try:
        assert (rig.owner.mode, rig.owner.last_chosen) == ("off", "off")
        selected: ModeChoice = await rig.owner.choose("wake word", "tool")
        assert selected.active == "off"
        assert selected.unavailable is not None and "custom.onnx" in selected.unavailable.readback
        rig.tap_command(rig.clock.now())
        # The driver handles the key transition before this queued choice.
        await rig.choose("off")
        assert shortcut_refusal.done() and shortcut_refusal.result() == selected.unavailable
        assert rig.owner.mode == "off"
        key = rig.keys[0]
        pressed = rig.clock.now()
        key(Pressed(pressed))
        key(LongPressed(pressed))
        audio = b"\x00\x10" * 320
        captured = floor.captured("desk", audio, audio, None, RATE, 1)
        assert captured is not None and captured.frame.audio == audio
        key(Released())
        assert floor.gate.ended == ("sent",)

        changed: ModeChoice = await rig.owner.choose("conversation", "page")
        assert changed.active == "conversation"
        declined: ModeChoice = await rig.owner.choose("wake word", "page")
        assert declined.active == "conversation" and declined.unavailable == selected.unavailable
        await rig.hear(b"s", b"S", b"q")
        await rig.turn_detector.judging.wait()
        await rig.choose("conversation")
        assert floor.gate.ended == ("sent", "sent")
    finally:
        await stopped(driving)

    restored = True
    restarted = Rig([], rig.owner.last_chosen)
    floor = FloorControl(restarted.clock, lambda _: None)
    driving = await start_desk(restarted, floor)
    try:
        changed: ModeChoice = await restarted.owner.choose("wake word", "page")
        assert changed.active == "wake word"
        await restarted.hear(b"q")
        await restarted.clock.scheduled(voiceturn.NO_INPUT_SECONDS)
        assert floor.gate.opened == "wake word"
    finally:
        await stopped(driving)


async def test_three_turns_with_no_push_to_talk_between_them_then_conversation_mode_turned_off() -> None:
    rig = Rig(verdicts=[False, True, True, False])
    driving = rig.start()
    await rig.tap()
    # A pause mid-thought held open, then the thought finished; a second turn; a third held open by its verdict, then
    # ended by the silence after it running on.
    await rig.hear(b"s", b"S", b"q", b"s", b"S", b"q")
    await rig.settle(10)
    await rig.hear(b"s", b"S", b"q")
    await rig.settle(13)
    await rig.hear(b"s", b"S", b"q", b"x")
    await rig.settle(16)
    await rig.tap()
    await rig.hear(b"s", b"S", b"q")
    for _ in range(20):
        await asyncio.sleep(0)
    await stopped(driving)
    assert rig.made == [*TAPPED, "disarm", "listen", *["arm", "start", "stop"] * 3, *TAPPED, "disarm", "deafen"]
    assert [(changed.was, changed.now, changed.by) for changed in rig.modes] == [
        ("off", "conversation", "tap"),
        ("conversation", "off", "tap"),
    ]
    # One event for each stint in a listening mode, emitted as the mode changes: the stint in conversation mode counts its turns.
    stints = [event for event in rig.events if event.event == "desk"]
    assert [(event.facts["listening_mode"], event.outcome) for event in stints] == [
        ("off", "ok"),
        ("conversation", "ok"),
        ("off", "cancelled"),
    ]
    desk = stints[1]
    counts = dict(desk.counts)
    assert {
        name: counts[name]
        for name in (
            "start",
            "stop",
            "held_open",
            "ended_on_silence",
            "by_conversation_mode",
            "to_conversation",
            "to_off",
        )
    } == {
        "start": 3,
        "stop": 3,
        "held_open": 2,
        "ended_on_silence": 1,
        "by_conversation_mode": 10,
        "to_conversation": 0,
        "to_off": 1,
    }
    judged = [event for event in rig.events if event.event == "desk.judged"]
    assert [event.facts["complete"] for event in judged] == [False, True, True, False]
    assert all(event.parent_id == desk.span_id for event in judged)
    # Each verdict says how much silence had run when Smart Turn was asked, and how much of it was judged.
    assert [(event.facts["trailing_silence_secs"], event.facts["judged_silence_secs"]) for event in judged] == [
        (verdict.trailing_silence_secs, verdict.judged_silence_secs) for verdict in rig.turn_detector.given
    ]
    changed = [event.facts for event in rig.events if event.event == "desk.mode_changed"]
    assert [(facts["was"], facts["now"], facts["by"]) for facts in changed] == [
        ("off", "conversation", "tap"),
        ("conversation", "off", "tap"),
    ]


async def test_off_the_room_opens_nothing_and_push_to_talk_still_talks() -> None:
    rig = Rig(verdicts=[])
    driving = rig.start()
    await rig.hear(b"s", b"S", b"q", b"x")
    await rig.key_tapped.wait()
    for event in (Pressed(1.0), LongPressed(1.0), Released()):
        rig.keys[0](event)
    await rig.settle(3)
    await stopped(driving)
    assert rig.made_by == [Made("arm", "push-to-talk"), Made("start", "push-to-talk"), Made("stop", "push-to-talk")]


async def test_a_mode_the_tool_chose_is_stepped_as_a_tap_is() -> None:
    rig = Rig(verdicts=[True])
    driving = rig.start()
    was = [await rig.choose("conversation")]
    await rig.hear(b"s", b"S", b"q")
    await rig.settle(4)
    was += [await rig.choose("conversation"), await rig.choose("off")]
    await rig.settle(5)
    await stopped(driving)
    assert rig.made == ["listen", "arm", "start", "stop", "deafen"]
    # The mode each choice found, as the driver stepped it; one chosen again changes nothing.
    assert was == ["off", "conversation", "conversation"]
    assert [(changed.was, changed.now, changed.by) for changed in rig.modes] == [
        ("off", "conversation", "tool"),
        ("conversation", "off", "tool"),
    ]


@pytest.mark.parametrize(("mode", "voice"), [("conversation", "conversation mode"), ("wake word", "wake word")])
async def test_a_restart_listens_in_the_mode_it_carried_as_a_tap_to_it_would_once_its_models_are_loaded(
    mode: ListeningMode, voice: Trigger
) -> None:
    rig = Rig(verdicts=[], mode=mode)
    driving = await rig.start_loading()
    # While the models load nothing hears the room: the desk's listening is off, holding the mode the restart carried, which
    # a restart now would carry on, and makes nothing of it, no listen move and no cue.
    assert (rig.made_by, rig.modes) == ([], [])
    assert (rig.owner.mode, rig.owner.last_chosen) == ("off", mode)
    rig.loaded.set()
    # Loaded, the gate is told the desk listens, and the change is said, as for a tap or the tool's choice.
    await rig.until(lambda: bool(rig.made))
    await stopped(driving)
    assert rig.made_by == [Made("listen", voice)]
    assert [(changed.was, changed.now, changed.by) for changed in rig.modes] == [("off", mode, "start")]
    assert (rig.owner.mode, rig.owner.last_chosen) == (mode, mode)


async def test_a_triple_tap_while_the_models_load_toggles_the_mode_chosen_not_the_off_the_desk_listens_in() -> None:
    rig = Rig(verdicts=[], mode="conversation")
    driving = await rig.start_loading()
    # Right Shift's triple tap from conversation mode, the mode the restart carried: off, though the desk has heard nothing.
    await rig.tap()
    for _ in range(20):
        await asyncio.sleep(0)
    assert (rig.owner.mode, rig.owner.last_chosen) == ("off", "off")
    rig.loaded.set()
    # Loaded at off, as chosen: nothing to listen for, and no change to say.
    assert await rig.choose("off") == "off"
    await stopped(driving)
    assert (rig.made, rig.modes) == ([*TAPPED, "disarm"], [])


async def test_a_start_at_off_moves_nothing_and_says_no_change() -> None:
    rig = Rig(verdicts=[])
    driving = rig.start()
    assert await rig.choose("off") == "off"
    await stopped(driving)
    assert (rig.made_by, rig.modes) == ([], [])
    assert (rig.owner.mode, rig.owner.last_chosen) == ("off", "off")


async def test_a_mode_a_page_chose_is_said_to_be_the_pages() -> None:
    rig = Rig(verdicts=[])
    driving = rig.start()
    chosen: ModeChoice = await rig.owner.choose("wake word", "page")
    assert (chosen.was, chosen.active) == ("off", "wake word")
    await stopped(driving)
    assert [(changed.was, changed.now, changed.by) for changed in rig.modes] == [("off", "wake word", "page")]


async def test_a_drive_cancelled_while_a_move_is_handed_on_leaves_the_owner_in_the_mode_the_desk_moved_to() -> None:
    rig = Rig(verdicts=[])
    handed = asyncio.Event()

    async def held(_act: Served) -> None:
        # The listen move's line, said through a speaker that never finishes: the change of listening mode is handed on after it.
        handed.set()
        await asyncio.Event().wait()

    driving = asyncio.create_task(
        drive(
            rig.clock,
            rig.tapped,
            rig.overheard,
            hearing_with(rig.turn_detector, unwoken),
            rig.spoken,
            rig.owner,
            held,
            rig.events.append,
        )
    )
    # The tool's choice, whose one move is the listen ahead of the change of listening mode.
    assert await rig.choose("conversation") == "off"
    await handed.wait()
    # A restart lands here, cancelling the drive inside the move: the mode the desk moved to is the one it carries.
    await stopped(driving)
    assert rig.modes == []
    assert (rig.owner.mode, rig.owner.last_chosen) == ("conversation", "conversation")


async def test_push_to_talk_talks_while_the_models_load_and_a_mode_chosen_then_is_listened_in_once_they_are() -> None:
    rig = Rig(verdicts=[])
    driving = await rig.start_loading()
    await rig.key_tapped.wait()
    for event in (Pressed(1.0), LongPressed(1.0), Released()):
        rig.keys[0](event)
    await rig.settle(3)
    # Chosen while nothing hears the room: the desk's listening is off, and its listen move and cue wait for the models.
    assert await rig.choose("conversation") == "off"
    assert (rig.owner.mode, rig.owner.last_chosen) == ("off", "conversation")
    assert rig.made_by == [Made("arm", "push-to-talk"), Made("start", "push-to-talk"), Made("stop", "push-to-talk")]
    rig.loaded.set()
    await rig.settle(4)
    await stopped(driving)
    assert rig.made_by[3:] == [Made("listen", "conversation mode")]
    assert [(changed.was, changed.now, changed.by) for changed in rig.modes] == [("off", "conversation", "tool")]


async def test_a_model_that_cannot_be_loaded_fails_the_drive() -> None:
    rig = Rig(verdicts=[])

    @asynccontextmanager
    async def unloadable() -> AsyncGenerator[tuple[TurnDetector, WakeWordDetector]]:
        raise OSError("no Smart Turn in the hub's cache, and no network")
        yield rig.turn_detector, unwoken

    with pytest.raises(ExceptionGroup) as failed:
        await drive(
            rig.clock, rig.tapped, rig.overheard, unloadable, rig.spoken, rig.owner, rig.served, rig.events.append
        )
    assert failed.group_contains(OSError, match="no network")


async def test_a_choice_whose_tool_call_was_cancelled_is_stepped_and_the_desk_goes_on() -> None:
    rig = Rig(verdicts=[])
    driving = rig.start()
    # The tool call asks, and is cancelled before the driver takes its choice: the user cutting the brain off.
    asking = asyncio.create_task(rig.choose("conversation"))
    await asyncio.sleep(0)
    asking.cancel()
    assert await rig.choose("off") == "conversation"
    await stopped(driving)
    assert rig.made == ["listen", "deafen"]


async def test_each_listening_mode_hears_from_where_it_started() -> None:
    rig = Rig(verdicts=[])
    resets: list[bool] = []

    async def woken(audio: bytes, begun: bool) -> Woken | None:
        resets.append(begun)
        return None

    driving = asyncio.create_task(
        drive(
            rig.clock,
            rig.tapped,
            rig.overheard,
            hearing_with(rig.turn_detector, woken),
            rig.spoken,
            rig.owner,
            rig.served,
            rig.events.append,
        )
    )
    # Off, nothing hears the room; the wake word's model hears from its listening mode's first buffer, reset each time it starts.
    await rig.hear(b"q")
    for mode in ("wake word", "off", "wake word"):
        await rig.choose(mode)
        await rig.hear(b"q", b"q")
        await rig.drained()
        for _ in range(20):
            await asyncio.sleep(0)
    await stopped(driving)
    assert resets == [True, False, True, False]


async def test_speech_begun_under_a_tap_of_shift_opens_a_turn_once_shift_is_up() -> None:
    rig = Rig(verdicts=[True])
    driving = rig.start()
    await rig.choose("conversation")
    rig.keys[0](Pressed(1.0))
    await rig.hear(b"s", b"S")
    await rig.drained()
    rig.keys[0](Released())
    await rig.hear(b"S", b"q")
    await rig.settle(6)
    await stopped(driving)
    assert rig.made == ["listen", "arm", "disarm", "arm", "start", "stop"]


async def test_detach_during_judgment_retires_the_turn_before_a_phone_press_or_late_verdict() -> None:
    rig = Rig([True])
    floor = FloorControl(rig.clock, lambda _: None)
    release = rig.turn_detector.thinking = asyncio.Event()
    driving = rig.start(floor=floor)
    try:
        await rig.choose("conversation")
        await rig.hear(b"s", b"S", b"q")
        await rig.turn_detector.judging.wait()
        assert floor.gate.turn_open
        edge = rig.keys[0]
        edge(InputChanged(False))
        assert floor.gate.ended == ("dropped",)
        assert floor.gate.state == "up"
        edge(Pressed(1))
        _ = floor.move("start", "phone push-to-talk")
        edge(InputChanged(True))
        edge(LongPressed(1))
        edge(Released())
        release.set()
        await rig.choose("off")
        assert floor.gate.ended == ("dropped",)
        assert floor.gate.opened == "phone push-to-talk"
    finally:
        await stopped(driving)


@pytest.mark.parametrize("release_first", [True, False])
async def test_release_or_lost_monitoring_commits_before_the_pending_detector_returns(release_first: bool) -> None:
    ears = HeldDetection()
    rig = Rig([])
    floor = FloorControl(rig.clock, lambda _: None)
    driving = rig.start(ears, floor=floor)
    try:
        await rig.choose("conversation")
        edge = rig.keys[0]
        edge(Pressed(1))
        edge(LongPressed(1))
        await rig.hear(b"S")
        await ears.entered.wait()
        if release_first:
            edge(Released())
        edge(TapInterrupted())
        edge(Released())
        assert floor.gate.ended == (("sent",) if release_first else ("dropped",))
        assert not floor.gate.turn_open
        ears.finish.set()
        await rig.choose("conversation")
        assert floor.gate.state == "listening"
        edge(Pressed(2))
        edge(LongPressed(2))
        await rig.choose("off")
        assert floor.gate.turn_open
        edge(Released())
        assert floor.gate.ended[-1] == "sent"
        assert len(floor.gate.ended) == 2
    finally:
        await stopped(driving)


async def test_a_verdict_ends_the_turn_it_judged_however_long_smart_turn_thinks() -> None:
    rig = Rig(verdicts=[True, True])
    rig.turn_detector.thinking = asyncio.Event()
    driving = rig.start()
    await rig.choose("conversation")
    # A pause is judged; while Smart Turn thinks, the user speaks again, and the silence after that runs on.
    await rig.hear(b"s", b"S", b"q")
    await rig.settle(3)
    await rig.hear(b"s", b"S", b"q", b"x")
    for _ in range(20):
        await asyncio.sleep(0)
    rig.turn_detector.thinking.set()
    await rig.settle(6)
    await stopped(driving)
    # The first verdict sends the first turn; the speech heard while it was given opens the next, which is judged too.
    assert rig.made[:7] == ["listen", "arm", "start", "stop", "arm", "start", "stop"]


async def test_a_stalled_desk_verdict_times_out_and_releases_queued_audio() -> None:
    rig = Rig([True])
    floor = FloorControl(rig.clock, lambda _: None)
    rig.turn_detector.thinking = asyncio.Event()
    driving = rig.start(floor=floor)
    try:
        await rig.choose("conversation")
        await rig.hear(b"s", b"S", b"q")
        await rig.turn_detector.judging.wait()
        assert floor.gate.turn_open

        sample = RoomAudio(bytes(2 * buffer(RATE)), rig.clock.now())
        queued = weakref.ref(sample)
        rig.audio.put_nowait(sample)
        del sample
        await rig.drained()
        assert queued() is not None

        rig.clock.advance(59)
        await settled()
        assert not driving.done()
        rig.keys[0](InputChanged(False))
        assert floor.gate.ended == ("dropped",)
        assert not floor.gate.turn_open

        rig.clock.advance(1)
        await settled()
        assert driving.done()
        with pytest.raises(ExceptionGroup) as failure:
            await driving
        [error] = failure.value.exceptions
        assert isinstance(error, TimeoutError)
        assert str(error) == "Smart Turn did not judge desk turn 1 within 60 s"
        [verdict] = [event for event in rig.events if event.event == "desk.judged"]
        assert (verdict.outcome, verdict.error) == ("failed", f"TimeoutError: {error}")
        assert queued() is None
    finally:
        if not driving.done():
            await stopped(driving)


async def test_a_wake_nothing_is_asked_after_is_dropped_when_the_ask_runs_out(monkeypatch: pytest.MonkeyPatch) -> None:
    # The ask window is moved in its one place, and the desk's drop moves with it.
    monkeypatch.setattr("hands.voice.voiceturn.NO_INPUT_SECONDS", 3.0)
    rig = Rig(verdicts=[])
    spoke = [False]

    async def woken(audio: bytes, begun: bool) -> Woken | None:
        said, spoke[0] = not spoke[0], True
        return Woken(rig.clock.now()) if said else None

    driving = asyncio.create_task(
        drive(
            rig.clock,
            rig.tapped,
            rig.overheard,
            hearing_with(rig.turn_detector, woken),
            rig.spoken,
            rig.owner,
            rig.served,
            rig.events.append,
        )
    )
    await rig.choose("wake word")
    await rig.hear(b"q")
    # The wake word's deadlines are set as it opens the turn, from the instant it was heard.
    await rig.clock.scheduled(voiceturn.NO_INPUT_SECONDS)
    rig.clock.advance_to(voiceturn.NO_INPUT_SECONDS)
    await rig.settle(4)
    await stopped(driving)
    assert rig.made_by == [
        Made("listen", "wake word"),
        Made("arm", "wake word"),
        Made("start", "wake word"),
        Made("drop", "wake word"),
    ]
    # Smart Turn starts the next turn with none of this one's audio in it.
    assert rig.turn_detector.cleared == 1


async def test_a_conversation_mode_turn_open_to_the_limit_is_sent_as_it_stands(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("hands.voice.pushtotalk.MAX_SPEECH_SECONDS", 3.0)
    rig = Rig(verdicts=[])
    driving = rig.start()
    await rig.choose("conversation")
    await rig.hear(b"s", b"S")
    await rig.clock.scheduled(3.0)
    rig.clock.advance_to(3.0)
    await rig.settle(4)
    await stopped(driving)
    assert rig.made_by == [
        Made("listen", "conversation mode"),
        Made("arm", "conversation mode"),
        Made("start", "conversation mode"),
        Made("timeout", "conversation mode"),
    ]
    assert rig.turn_detector.cleared == 1


WINDOWED = [Made(move, "follow-up window") for move in ("listen", "arm", "start", "stop", "deafen")]
ASKED = ("Should I push?",)
STOPPED_SPEAKING = HandsStoppedSpeaking(0.0, "desk", ASKED)


async def test_quiet_before_the_sender_stops_keeps_the_immediate_answer_without_a_mid_sentence_turn() -> None:
    rig = Rig([True])
    driving = rig.start()
    try:
        await rig.say(DeskQuiet(ASKED))
        await rig.until(lambda: rig.made == ["listen"])
        await rig.hear(b"s", b"S")
        await rig.drained()
        await rig.say(HandsStartedSpeaking())
        await rig.until(lambda: rig.made == ["listen", "deafen"])
        assert not rig.windows
        await rig.say(DeskQuiet(ASKED))
        await rig.until(lambda: len(rig.made) == 3)
        await rig.hear(b"s", b"S", b"q")
        await rig.drained()
        await rig.say(STOPPED_SPEAKING)
        await rig.until(lambda: len(rig.made) == 7)
        assert rig.made_by[2:] == WINDOWED
    finally:
        await stopped(driving)


async def test_a_wake_in_a_pause_is_heard_before_the_next_sentence() -> None:
    rig = Rig([], mode="wake word")
    heard: list[bytes] = []

    async def wake(audio: bytes, _begun: bool) -> Woken | None:
        heard.append(audio)
        return Woken(rig.clock.now()) if audio == b"wake" else None

    driving = rig.start(woken=wake)
    try:
        await rig.until(lambda: rig.made == ["listen"])
        await rig.say(DeskQuiet(ASKED))
        _ = await rig.choose("wake word")
        await rig.hear(b"wake")
        await rig.drained()
        _ = await rig.choose("wake word")
        await rig.say(HandsStartedSpeaking())
        _ = await rig.choose("wake word")
        assert heard == [b"wake"]
        assert rig.made_by == [Made(move, "wake word") for move in ("listen", "arm", "start")]
    finally:
        await stopped(driving)


class HeldDetection(ScriptedEars):
    """A single detector callback waiting while a physical key or quit takes effect."""

    def __init__(self) -> None:
        super().__init__([])
        self.entered = asyncio.Event()
        self.finish = asyncio.Event()

    @override
    async def detect(self, audio: bytes) -> VADState:
        self.entered.set()
        await self.finish.wait()
        return await super().detect(audio)


async def test_a_late_detection_cannot_open_a_turn_even_after_returning_to_the_same_mode() -> None:
    rig, ears = Rig([]), HeldDetection()
    floor = FloorControl(rig.clock, lambda _: None)
    driving = rig.start(ears, floor=floor)
    try:
        await rig.choose("conversation")
        await rig.hear(b"S", b"S")
        await ears.entered.wait()
        rig.tap_command(1)
        rig.tap_command(2)
        assert rig.owner.mode == "off"
        await rig.tap()
        assert rig.owner.mode == "conversation"
        ears.finish.set()
        await rig.choose("conversation")
        assert not floor.gate.turn_open
        assert not floor.gate.ended
        await rig.hear(b"S")
        await rig.drained()
        await rig.choose("conversation")
        assert floor.gate.turn_open
    finally:
        await stopped(driving)


@pytest.mark.parametrize("mode", ["off", "wake word"])
async def test_quit_retires_the_detector_and_the_input_while_follow_up_is_open(mode: ListeningMode) -> None:
    rig, ears = Rig([], mode), HeldDetection()
    floor = FloorControl(rig.clock, lambda _: None)
    driving = rig.start(ears, floor=floor)
    await rig.choose(mode)
    await rig.say(STOPPED_SPEAKING)
    await rig.until(lambda: bool(rig.windows))
    await rig.hear(b"S")
    await ears.entered.wait()
    await stopped(driving)
    ears.finish.set()
    rig.clock.advance(10)
    assert not floor.gate.turn_open
    assert not floor.gate.ended
    assert not rig.keys
    assert not rig.hearing


@pytest.mark.parametrize("wake", [True, False])
async def test_a_hold_over_a_window_or_unanswered_wake_delivers_only_the_held_request_from_the_press(wake: bool) -> None:
    rig = Rig([])
    floor = FloorControl(rig.clock, lambda _: None)
    onsets: list[float | None] = []
    floor.on_desk_capture(lambda _, at: onsets.append(at))

    async def woken(audio: bytes, begun: bool) -> Woken | None:
        return Woken(rig.clock.now())

    driving = rig.start(floor=floor, woken=woken)
    try:
        await rig.choose("wake word")
        if wake:
            await rig.hear(b"S")
            await rig.until(lambda: floor.gate.turn_open)
        else:
            await rig.say(STOPPED_SPEAKING)
            await rig.until(lambda: bool(rig.windows))
        key = rig.keys[0]
        key(Pressed(1))
        rig.clock.advance_to(2)
        key(LongPressed(1))
        key(Released())
        assert onsets[-1] == 1
        assert floor.gate.ended == (("dropped", "sent") if wake else ("sent",))
    finally:
        await stopped(driving)


class FramedEars(ScriptedEars):
    """A controlled verdict on a whole Silero frame, with the real callback framing."""

    def __init__(self) -> None:
        super().__init__([True])
        self.frames = DetectorFrames(512)
        self.last = b""
        self.state = VADState.QUIET

    @property
    @override
    def pending_samples(self) -> int:
        return self.frames.pending_samples

    @override
    async def detect(self, audio: bytes) -> VADState:
        if frame := self.frames.take(audio):
            self.state = VADState.SPEAKING if any(frame) else VADState.QUIET
        return self.state

    @override
    async def finish_detection(self) -> VADState | None:
        self.last = self.frames.finish()
        self.state = VADState.STARTING if any(self.last) else VADState.QUIET
        return self.state


class HeldModel:
    def __init__(self) -> None:
        self.loop = asyncio.get_running_loop()
        self.entered: asyncio.Future[None] = self.loop.create_future()
        self.release = threading.Event()

    def wait(self) -> None:
        _ = self.loop.call_soon_threadsafe(self.entered.set_result, None)
        _ = self.release.wait()


class HeldSilero(FramedEars):
    def __init__(self, model: HeldModel, stage: str) -> None:
        super().__init__()
        self.model = model
        self.stage = stage

    @override
    async def detect(self, audio: bytes) -> VADState:
        if self.stage == "detect":
            await asyncio.to_thread(self.model.wait)
        return await super().detect(audio)

    @override
    async def finish_detection(self) -> VADState | None:
        assert self.frames.pending_samples
        await asyncio.to_thread(self.model.wait)
        return await super().finish_detection()


@dataclass
class HeldWakeWord(WakeWord):
    model: HeldModel

    @override
    def reset(self) -> None:
        pass

    @override
    def score(self, audio: bytes) -> float:
        self.model.wait()
        return 0.0


@pytest.mark.parametrize(
    ("stage", "expect"),
    [
        ("detect", "Silero did not detect speech at the desk"),
        ("finish detection", "Silero did not finish detecting speech at the desk"),
        ("wake while listening", "Wake word scoring did not complete at the desk"),
        ("wake during a pause", "Wake word scoring did not complete at the desk"),
    ],
)
async def test_a_stalled_desk_model_releases_the_capture_queue(
    stage: Literal["detect", "finish detection", "wake while listening", "wake during a pause"], expect: str
) -> None:
    model = HeldModel()
    mode = "wake word" if stage.startswith("wake") else "off"
    rig = Rig([], mode=mode)
    woken = listening(rig.clock, HeldWakeWord(model), rig.events.append)
    ears = HeldSilero(model, stage)
    driving = rig.start(ears, woken=woken)
    try:
        if mode == "wake word":
            await rig.until(lambda: rig.made == ["listen"])
            if stage == "wake during a pause":
                await rig.say(DeskQuiet(ASKED))
                _ = await rig.choose(mode)
        else:
            await rig.say(STOPPED_SPEAKING)
            await rig.until(lambda: bool(rig.windows))
        if stage == "finish detection":
            rig.clock.advance_to(4.99)
            rig.audio.put_nowait(RoomAudio(bytes(640), 4.97))
            await rig.drained()
            _ = await rig.choose("off")
            rig.clock.advance_to(5.2)
        await rig.hear(bytes(640))
        await model.entered
        if mode == "wake word":
            assert bool(ears.pending_samples) == (stage == "wake while listening")

        sample = RoomAudio(b"\x01\x00" * 320, rig.clock.now())
        queued = weakref.ref(sample)
        rig.audio.put_nowait(sample)
        del sample
        await rig.drained()
        assert queued() is not None

        rig.clock.advance(59)
        await settled()
        assert not driving.done()
        rig.clock.advance(1)
        await settled()
        assert driving.done()
        with pytest.raises(ExceptionGroup) as failure:
            await driving
        [error] = failure.value.exceptions
        assert isinstance(error, TimeoutError)
        assert str(error) == f"{expect} within 60 s"
        assert queued() is None
        assert not model.release.is_set()
    finally:
        model.release.set()
        if not driving.done():
            await stopped(driving)


async def test_desk_fails_and_releases_capture_when_timely_detection_cannot_keep_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(turnlife, "MAX_PENDING_TURN_EVENTS", 3)
    rig = Rig([], mode="conversation")
    detected: list[int] = []

    class SlowDetection(ScriptedEars):
        @override
        async def detect(self, audio: bytes) -> VADState:
            sequence = int.from_bytes(audio[:2], "little")
            detected.append(sequence)
            await rig.clock.sleep(0.040)
            return VADState.SPEAKING if sequence == 4 else VADState.QUIET

    driving = rig.start(SlowDetection([]))
    awaiting_detection: list[weakref.ReferenceType[RoomAudio]] = []
    try:
        await rig.until(lambda: rig.made == ["listen"])
        for index in range(1, 9):
            # Let a detection due on this capture tick run first.
            rig.clock.advance_to(index * 0.021)
            await settled()
            sample = RoomAudio(index.to_bytes(2, "little") * 320, rig.clock.now())
            if 5 <= index <= 7:
                awaiting_detection.append(weakref.ref(sample))
            rig.audio.put_nowait(sample)
            del sample
            await rig.drained()
            await settled()
            if index == 7:
                assert detected == [1, 2, 3, 4]
                assert all(ref() is not None for ref in awaiting_detection)
        assert not driving.done()
        assert all(ref() is None for ref in awaiting_detection)
        rig.clock.advance(0.021)
        await settled()
        assert driving.done()
        with pytest.raises(ExceptionGroup) as failure:
            await driving
        [error] = failure.value.exceptions
        assert isinstance(error, RuntimeError)
        assert str(error) == "desk turn driver exceeded 3 pending events"
        assert detected == [1, 2, 3, 4]
        assert rig.made == ["listen"]
    finally:
        if not driving.done():
            await stopped(driving)


@pytest.mark.parametrize(("at", "before", "inside"), [(4.99, 160, False), (4.99, 160, True), (4.99999, 1, False)])
async def test_the_deadline_splits_a_callback_and_resolves_the_last_partial_frame(
    at: float, before: int, inside: bool
) -> None:
    rig, ears = Rig([]), FramedEars()
    floor = FloorControl(rig.clock, lambda _: None)
    onsets: list[float | None] = []
    floor.on_desk_capture(lambda _, onset: onsets.append(onset))
    driving = rig.start(ears, floor=floor)
    word = b"\x01\x00" * 320
    first = word[:before * 2] if inside else bytes(before * 2)
    try:
        await rig.say(STOPPED_SPEAKING)
        await rig.until(lambda: bool(rig.windows))
        rig.clock.advance_to(at)
        rig.audio.put_nowait(RoomAudio(bytes(640), at - 0.02))
        await rig.drained()
        _ = await rig.choose("off")
        rig.clock.advance_to(5.2)
        # Complete the last detector frame with silence even when speech starts
        # immediately after the deadline in this same device callback.
        rig.audio.put_nowait(RoomAudio(first + word[len(first):], at))
        for index, audio in enumerate((word, word, bytes(640), bytes(640), bytes(640)), start=1):
            rig.audio.put_nowait(RoomAudio(audio, at + index * 0.02))
        await rig.drained()
        _ = await rig.choose("off")
        assert ears.last == bytes(640) + first + bytes((512 - 320 - before) * 2)
        assert onsets == ([at - 0.02] if inside else [])
        assert rig.made_by == (WINDOWED if inside else [WINDOWED[0], WINDOWED[-1]])
    finally:
        await stopped(driving)


@pytest.mark.parametrize("at", [4.999, 5.001])
async def test_capture_time_decides_a_late_buffer_and_a_long_answer_can_finish(at: float) -> None:
    rig = Rig([True])
    driving = rig.start()
    try:
        await rig.say(STOPPED_SPEAKING)
        await rig.until(lambda: bool(rig.windows))
        rig.clock.advance_to(4.99)
        rig.audio.put_nowait(RoomAudio(b"q", 4.91))
        await rig.drained()
        rig.clock.advance_to(5.08)
        rig.audio.put_nowait(RoomAudio(b"s", at))
        rig.audio.put_nowait(RoomAudio(b"S", at + 0.2))
        rig.clock.advance_to(9)
        await rig.hear(b"q")
        await rig.drained()
        await rig.choose("off")
        assert rig.made_by == (WINDOWED if at < 5 else [WINDOWED[0], WINDOWED[-1]])
    finally:
        await stopped(driving)


async def test_off_the_room_is_heard_only_in_the_window_after_hands_spoke_from_its_start_and_speech_there_is_a_turn() -> (
    None
):
    rig = Rig(verdicts=[True])
    driving = rig.start()
    # Off, what may be speech opens nothing, and is no part of what the window hears.
    await rig.hear(b"s")
    await rig.drained()
    await rig.say(STOPPED_SPEAKING)
    await rig.until(lambda: bool(rig.windows))
    await rig.hear(b"s", b"S", b"q")
    await rig.settle(len(WINDOWED))
    await stopped(driving)
    assert rig.windows == [FollowUpWindowOpened(FollowUpWindowOver(FOLLOW_UP_WINDOW_SECONDS), ASKED)]
    assert rig.made_by == WINDOWED
    # Heard from the window's start, with nothing of the room before it.
    assert rig.turn_detector.resets == 1
    (desk,) = (event for event in rig.events if event.event == "desk")
    assert {
        name: desk.counts[name]
        for name in ("hands_stopped_speaking", "windows", "closed_answered", "by_follow_up_window", "heard")
    } == {"hands_stopped_speaking": 1, "windows": 1, "closed_answered": 1, "by_follow_up_window": 5, "heard": 3}
    # Each stop is its own event, with the words the window was opened for.
    stops = [event.facts for event in rig.events if event.event == "desk.hands_stopped"]
    assert stops == [{"asked": ASKED, "window": "opened", "until": FOLLOW_UP_WINDOW_SECONDS}]


async def test_off_after_words_that_ask_nothing_the_quiet_and_the_stop_hear_nothing_and_say_why() -> None:
    rig = Rig(verdicts=[True])
    driving = rig.start()
    await rig.say(DeskQuiet(()))
    # Speech in the quiet after news is the room's, heard by nothing and kept for nothing.
    await rig.hear(b"s", b"S", b"q")
    await rig.drained()
    await rig.say(HandsStoppedSpeaking(0.0, "desk", ()))
    # Answered once everything told before it has been stepped, the stop included: it opened nothing for the driver to serve.
    _ = await rig.choose("off")
    await rig.hear(b"s", b"S", b"q")
    await rig.drained()
    _ = await rig.choose("off")
    await stopped(driving)
    assert (rig.windows, rig.made_by) == ([], [])
    (desk,) = (event for event in rig.events if event.event == "desk")
    assert (desk.counts["hands_stopped_speaking"], desk.counts["no_window_not_asked"], desk.counts["heard"]) == (1, 1, 0)
    stops = [event.facts for event in rig.events if event.event == "desk.hands_stopped"]
    assert stops == [{"asked": (), "window": "not asked"}]


@pytest.mark.parametrize("exit_wake", [False, True])
async def test_a_follow_up_over_the_last_words_keeps_its_onset_across_a_mode_change(exit_wake: bool) -> None:
    rig = Rig(verdicts=[True], mode="wake word")
    floor = FloorControl(rig.clock, lambda _: None)
    onsets: list[float | None] = []
    floor.on_desk_capture(lambda _, at: onsets.append(at))
    driving = rig.start(floor=floor)
    # The user starts a follow-up before hands has stopped speaking: the desk, between turns, opens nothing on it.
    onset = rig.clock.now()
    await rig.hear(b"s", b"S")
    await rig.drained()
    rig.clock.advance(0.2)
    await rig.say(STOPPED_SPEAKING)
    await rig.until(lambda: bool(rig.windows))
    if exit_wake:
        rig.tap_command(1)
        assert rig.owner.mode == "off"
    await rig.hear(b"S", b"q")
    await rig.drained()
    await rig.choose(rig.owner.mode)
    await stopped(driving)
    assert onsets == [onset]
    assert rig.made_by == [
        Made("listen", "wake word"),
        *(Made(move, "follow-up window") for move in ("arm", "start", "stop")),
        *([Made("deafen", "follow-up window")] if exit_wake else []),
    ]


async def test_a_window_nothing_was_said_in_closes_when_it_is_due_and_is_counted_as_run_out() -> None:
    rig = Rig(verdicts=[])
    driving = rig.start()
    await rig.say(STOPPED_SPEAKING)
    await rig.clock.scheduled(FOLLOW_UP_WINDOW_SECONDS)
    rig.clock.advance_to(FOLLOW_UP_WINDOW_SECONDS)
    await rig.settle(2)
    await stopped(driving)
    assert rig.made_by == [Made("listen", "follow-up window"), Made("deafen", "follow-up window")]
    (desk,) = (event for event in rig.events if event.event == "desk")
    assert {name: desk.counts[name] for name in ("windows", "closed_time", "closed_hands", "closed_answered")} == {
        "windows": 1,
        "closed_time": 1,
        "closed_hands": 0,
        "closed_answered": 0,
    }


async def test_off_a_window_closed_and_opened_again_between_two_buffers_is_heard_from_scratch_and_each_stop_is_accounted_for() -> (
    None
):
    rig = Rig(verdicts=[])
    driving = rig.start()
    await rig.say(STOPPED_SPEAKING)
    await rig.until(lambda: len(rig.windows) == 1)
    await rig.hear(b"q")
    await rig.drained()
    # Hands speaks again and stops once more, with no buffer heard between.
    await rig.say(HandsStartedSpeaking())
    await rig.say(HandsStoppedSpeaking(1.0, "phone", ASKED))
    await rig.say(STOPPED_SPEAKING)
    await rig.until(lambda: len(rig.windows) == 2)
    # What may be speech, armed for once its buffer is stepped: listen, deafen, listen, arm.
    await rig.hear(b"s")
    await rig.settle(4)
    await stopped(driving)
    # Reset where the desk began to hear the room again.
    assert rig.turn_detector.resets == 2
    (desk,) = (event for event in rig.events if event.event == "desk")
    assert {
        name: desk.counts[name] for name in ("hands_stopped_speaking", "windows", "no_window_phone", "closed_hands")
    } == {
        "hands_stopped_speaking": 3,
        "windows": 2,
        "no_window_phone": 1,
        "closed_hands": 1,
    }


def unfetchable() -> Callable[[OnMLX], object]:
    raise OSError("no Smart Turn in the hub's cache, and no network")


def fetched_already() -> Callable[[OnMLX], object]:
    return lambda _on: None


class Unloadable:
    def __init__(self, on: OnMLX, port: Callable[[OnMLX], object], clock: Clock, sample_rate: int) -> None:
        raise OSError("no Smart Turn weights the port can read")


@pytest.mark.parametrize(
    "patched", [{"fetched": unfetchable}, {"fetched": fetched_already, "SmartTurn": Unloadable}], ids=["fetch", "load"]
)
async def test_ears_that_cannot_be_loaded_fail_as_the_unit_they_were_loaded_for_whoever_hears_with_them(
    patched: Mapping[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The phone's turn detector is loaded as the daemon starts and before its page is answered, so a load that fails is the start's failure,
    named `phone.loaded`; the desk's is `desk.loaded`: their port fetched off the MLX thread or loaded on it."""
    for attribute, value in patched.items():
        monkeypatch.setattr(deskdriver, attribute, value)
    for name in ("phone.loaded", "desk.loaded"):
        events: list[WideEvent] = []
        with pytest.raises(OSError, match="no Smart Turn"):
            async with deskdriver.loaded(VirtualClock(), 16000, events.append, name):
                pytest.fail("turn_detector that could not be loaded were given to what hears with them")
        [failed] = events
        assert (failed.event, failed.outcome) == (name, "failed")


# 9 s of speech, more than the 8 s Smart Turn judges, each sample telling where in the speech it was said.
SPEECH = array("h", (at % 30000 + 1 for at in range(9 * RATE)))
# Each entry of audio Smart Turn is handed is 30 ms, so the cut lands inside one, as it does in the phone's resampled audio.
ENTRY = 3 * RATE // 100


def spoken(hear: Callable[[bytes, bool], object], silence: float) -> list[float]:
    """SPEECH, then `silence` seconds of quiet, handed to `hear` an entry at a time; and what Smart Turn is to judge of
    them, as the model receives it: the 8 s that end the most of the silence it judges."""
    quiet = array("h", bytes(2 * round(silence * RATE)))
    for audio, is_speech in ((SPEECH, True), (quiet, False)):
        for at in range(0, len(audio), ENTRY):
            _ = hear(audio[at : at + ENTRY].tobytes(), is_speech)
    judged = SPEECH + quiet[: round(min(silence, MAX_JUDGED_SILENCE_SECS) * RATE)]
    return [sample / 32768 for sample in judged[-8 * RATE :]]


class Given:
    """Smart Turn's model as the test plays it, whether the desk's MLX port, Pipecat's CPU model, or the test's own: each
    segment it was given to judge, as the model receives it, and the same verdict on every one."""

    def __init__(self, complete: bool) -> None:
        self.segments: list[npt.NDArray[np.float32]] = []
        self._verdict: dict[str, object] = {"prediction": int(complete), "probability": 0.9 if complete else 0.1}

    def judged(self, audio: npt.NDArray[np.float32]) -> dict[str, object]:
        self.segments.append(audio)
        return self._verdict

    def predict_endpoint(self, audio: npt.NDArray[np.float32], *, sample_rate: int) -> SimpleNamespace:
        assert sample_rate == RATE, "the port is told the rate the desk hears at"
        return SimpleNamespace(**self.judged(audio))


Load = Callable[[Given, Callable[[WideEvent], None], pytest.MonkeyPatch], AbstractAsyncContextManager[Models]]


def mlx(
    given: Given, emit: Callable[[WideEvent], None], monkeypatch: pytest.MonkeyPatch
) -> AbstractAsyncContextManager[Models]:
    """The desk's load, its port the test's."""

    def ported(_on: OnMLX) -> Given:
        return given

    monkeypatch.setattr(deskdriver, "fetched", lambda: ported)
    return deskdriver.loaded(VirtualClock(), RATE, emit, "desk.loaded")


def cpu(
    given: Given, emit: Callable[[WideEvent], None], monkeypatch: pytest.MonkeyPatch
) -> AbstractAsyncContextManager[Models]:
    """A CPU hub's load, the test's judging in place of the ONNX model's."""

    def predicted(_model: LocalSmartTurnAnalyzerV3, audio: npt.NDArray[np.float32]) -> dict[str, object]:
        return given.judged(audio)

    monkeypatch.setattr(LocalSmartTurnAnalyzerV3, "_predict_endpoint", predicted)
    return deskdriver.cpu_models(VirtualClock(), RATE, emit)


# The desk's warm-up is timed on the test's clock, which does not move; Pipecat's CPU model runs none.
@pytest.mark.parametrize(("load", "warmup"), [(mlx, 0.0), (cpu, None)], ids=["mlx", "cpu"])
@pytest.mark.parametrize("silence", [STOP_SECS, 0.1], ids=["the detector's stop", "less than is judged"])
@pytest.mark.parametrize("complete", [False, True], ids=["incomplete", "complete"])
async def test_smart_turn_judges_the_8_s_that_end_its_own_silence_after_the_speech_however_long_the_detector_waited(
    load: Load, warmup: float | None, silence: float, complete: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    given, events = Given(complete), list[WideEvent]()
    clock_smart_turn(monkeypatch)
    async with load(given, events.append, monkeypatch) as models:
        warmed = len(given.segments)
        judged = spoken(models.heard, silence)
        verdict = await models.judge()
        # Asked again: a verdict that ended the turn let go of it, and one that did not kept it.
        again = await models.judge()
    assert np.array_equal(given.segments[warmed], judged)
    assert (verdict.complete, verdict.trailing_silence_secs, verdict.judged_silence_secs) == (
        complete,
        pytest.approx(silence),
        pytest.approx(min(silence, MAX_JUDGED_SILENCE_SECS)),
    )
    assert (len(given.segments) - warmed, again.metrics is None) == ((1, True) if complete else (2, False))
    # Every load says how long the detector waits before Smart Turn is asked, the most of that silence it judges, and how
    # long its warm-up took.
    [loaded] = events
    facts = ("vad_stop_secs", "smart_turn_max_judged_silence_secs", "smart_turn_warmup_secs")
    assert {name: loaded.facts[name] for name in facts} == {
        "vad_stop_secs": STOP_SECS,
        "smart_turn_max_judged_silence_secs": MAX_JUDGED_SILENCE_SECS,
        "smart_turn_warmup_secs": warmup,
    }


class Played(TrimmingSmartTurn):
    """Pipecat's Smart Turn analyzer as hands judges with it, its model the test's."""

    def __init__(self, given: Given) -> None:
        super().__init__(sample_rate=RATE)
        self.set_sample_rate(RATE)
        self._given = given

    @override
    def _predict_endpoint(self, audio_array: npt.NDArray[np.float32]) -> dict[str, object]:
        return self._given.judged(audio_array)


async def test_smart_turn_releases_old_speech_and_can_still_judge_after_a_long_pause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock_smart_turn(monkeypatch)
    given = Given(complete=False)
    turn = Played(given)
    _ = turn.append_audio(SPEECH[:ENTRY].tobytes(), True)
    oldest = weakref.ref(turn._audio_buffer[0][1])
    try:
        for at in range(0, len(SPEECH), ENTRY):
            _ = turn.append_audio(SPEECH[at : at + ENTRY].tobytes(), True)
        judged = spoken(turn.append_audio, turn.params.stop_secs - ENTRY / RATE)
        assert oldest() is None
        verdict = await turn.judge()
    finally:
        await turn.cleanup()

    assert verdict.metrics is not None
    assert np.array_equal(given.segments[0], judged)


async def test_asked_as_pipecat_asks_smart_turn_judges_what_it_judges_when_hands_asks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock_smart_turn(monkeypatch)
    given = Given(complete=False)
    turn = Played(given)
    judged = spoken(turn.append_audio, STOP_SECS)
    try:
        state, _ = await turn.analyze_end_of_turn()
        verdict = await turn.judge()
    finally:
        await turn.cleanup()
    assert (state, verdict.complete) == (EndOfTurnState.INCOMPLETE, False)
    assert [np.array_equal(segment, judged) for segment in given.segments] == [True, True]


async def test_a_silence_counted_past_the_audio_pipecat_keeps_fails_the_verdict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock_smart_turn(monkeypatch)
    turn = Played(Given(complete=False))
    _ = turn.append_audio(SPEECH[:ENTRY].tobytes(), True)
    # A count of silence no audio was kept for, as a Pipecat that let go of audio it still counted would leave it.
    turn._silence_ms = 1000.0
    with pytest.raises(ValueError, match="cutting the last 12800 samples of a buffer that holds 480"):
        _ = await turn.judge()


@pytest.mark.parametrize("release", [True, False])
async def test_a_hold_reached_mid_question_ends_one_clip_with_its_original_trigger(release: bool) -> None:
    rig = Rig([])
    floor = FloorControl(rig.clock, lambda _: None)

    async def woken(audio: bytes, begun: bool) -> Woken | None:
        return Woken(rig.clock.now()) if audio == b"q" else None

    driving = rig.start(floor=floor, woken=woken)
    try:
        await rig.choose("wake word")
        await rig.hear(b"q")
        await rig.until(lambda: floor.gate.turn_open)
        key = rig.keys[0]
        key(Pressed(1))
        await rig.hear(b"S")
        await rig.drained()
        await rig.choose("wake word")
        key(LongPressed(1))
        assert not floor.gate.ended
        assert floor.gate.opened == "wake word"
        if not release:
            key(TapInterrupted())
        key(Released())
        assert floor.gate.ended == (("sent",) if release else ("dropped",))
        assert not floor.gate.turn_open
    finally:
        await stopped(driving)


# The window, which a press spanning hands' last sample is disarmed into, opens off; conversation mode has none.
@pytest.mark.parametrize(("mode", "speech_first"), [("off", False), ("conversation", True)])
async def test_switching_triggers_cannot_confirm_a_draft_the_recording_started_before_hearing(
    tmp_path: Path, mode: ListeningMode, speech_first: bool
) -> None:
    desk = Conversation(tmp_path)
    await start_conversation(desk)
    _ = await draft_call(desk, "stage_draft", session=SHOP, text=QUESTION, resolutions=[])
    await desk.focus(BILL)
    _ = await draft_call(
        desk, "amend_draft", original="the tests", text="just the unit tests", resolutions=[], played=False
    )
    receipt = desk.spans.readback_receipt(str(desk.calls))
    assert receipt is not None
    rig = Rig([], mode)
    rig.clock = desk.clock
    floor = FloorControl(desk.clock, lambda _: None)
    floor.on_desk_capture(desk.actions.desk_capture)
    ears = HeldDetection()
    ears.finish.set()
    driving = rig.start(ears, floor=floor)
    try:
        await rig.choose(mode)
        key = rig.keys[0]
        pressed = desk.clock.now()
        if speech_first:
            await rig.hear(b"s")
            await rig.until(lambda: floor.gate.state == "arming")
            ears.finish.clear()
            ears.entered.clear()
        else:
            key(Pressed(pressed))
        turn = floor.gate.turn
        assert desk.actions.offered_on_press("desk", turn) is None
        desk.clock.advance(0.1)
        receipt.confirm()
        assert desk.actions.offered("desk") is not None
        await rig.say(HandsStoppedSpeaking(desk.clock.now(), "desk", ASKED))
        if speech_first:
            pressed = desk.clock.now()
            key(Pressed(pressed))
        else:
            await rig.until(lambda: bool(rig.windows))
        desk.clock.advance(0.1)
        await rig.hear(b"S")
        if speech_first:
            await ears.entered.wait()
        else:
            await rig.until(lambda: floor.gate.turn_open)
        key(LongPressed(pressed))
        key(Released())
        ears.finish.set()
        await rig.choose(mode)
        assert floor.gate.ended == ("sent",)
        assert desk.actions.offered_on_press("desk", turn) is None
        assert not desk.writes
    finally:
        await stopped(driving)
