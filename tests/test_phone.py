"""The phone's call, made by a page played here by aiortc over loopback: its microphone and button in, hands' speech out."""

import asyncio
import base64
import datetime
import itertools
import json
import ssl
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from types import SimpleNamespace
from typing import Protocol, cast, get_args, override
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
import torch
from aiohttp import ClientSession, web
from aioice import ice
from aiohttp.test_utils import TestClient, TestServer
from aiortc import MediaStreamTrack, RTCConfiguration, RTCDataChannel, RTCPeerConnection, RTCSctpTransport, RTCSessionDescription
from av import AudioFrame, AudioResampler
from conftest import captured_under, consuming, events, patiently, running, settled
from cryptography import x509
from doorbell import Doorbell
from fakechildren import FakeChildren
from loguru import logger
from phonehearing import hearing
from pipecat.frames.frames import Frame, InterruptionFrame, OutputAudioRawFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.local.audio import LocalAudioTransportParams
from pocket_tts import TTSModel
from pyee.asyncio import AsyncIOEventEmitter
from served import no_session_detail
from test_clipowner import Scripted, rigged
from test_wake import enqueue

from hands.clock import SYSTEM, Clock
from hands.core.bearer import bearer
from hands.core.brainwork import BrainWork, Idle, NotWorking, StopOutcome
from hands.core.front import ClientSessionOpened, FrontUnread
from hands.core.place import ClientCall, LineDelivery
from hands.core.playback import Labelled, hands_says
from hands.core.session import SessionId
from hands.daemon.config import Config, SampleLines, Settings
from hands.sessions.audit import Entry
from hands.sessions.home import Home
from hands.sessions.hostlistener import HostOrder, HostReport
from hands.sessions.hostregistry import HostRegistry
from hands.sessions.hostreport import AtWork, HostSession, HostSnapshot, SessionEnded, dropped, host_name
from hands.sessions.payload import Payload, Rejected
from hands.sessions.summaries import Summaries
from hands.sessions.wide import WideEvent, begun, unit
from hands.virtualclock import VirtualClock
from hands.voice import phone as phone_module
from hands.voice import phonepage
from hands.voice.bearerroute import NO_TOKEN, REFUSED
from hands.voice.callprotocol import silence_message
from hands.voice.clientfront import ClientViews
from hands.voice.clips import Clip, ReplyAddress, Sound, Synthesis
from hands.voice.cues import OPENED, SENT
from hands.voice.echo import EchoCanceller
from hands.voice.floorcontrol import FloorControl, Gate, GatedAudio, GateWritten
from hands.voice.gallerypage import Gallery
from hands.voice.microphone import GatedAudioTransport, Input, Output, PortAudio
from hands.voice.milestone import (
    UNHEARD,
    ClipDiscarded,
    ClipMilestone,
    ClipOpened,
    ClipReleased,
    Milestone,
    Told,
    TurnUnopened,
)
from hands.voice.pairing import Grant
from hands.voice.phone import (
    Asked,
    CallDeclined,
    CallLeft,
    CallRefused,
    CallUnreached,
    Offer,
    Opened,
    Phone,
    Silence,
    Unopened,
    answer,
    parse_said,
)
from hands.voice.phoneaddress import (
    RENEW_DAYS,
    Tailnet,
    Untailed,
    not_after,
    own_certificate,
    phone_token,
    server_context,
)
from hands.voice.phonepage import APP_PATHS, APP_SCRIPTS, ROW, Calls, InApp, app_page, phone_pages
from hands.voice.pinnedfile import PinnedCache
from hands.voice.player import Player
from hands.voice.pushtotalk import MAX_SPEECH_SECONDS
from hands.voice.routedspeaker import RoutedSpeaker
from hands.voice.summaries import SummaryStore
from hands.voice.synthesis import Ended, Made
from hands.voice.transcript import BargeIn, Heard, Line, Saying, Spoken
from hands.voice.turnstop import Typed
from hands.voice.voicechoice import DEFAULT, Chosen, Voice
from hands.voice.voices import ClientVoice, InterruptedPreview, Voices, hands_tts
from hands.voice.wakemodels import WakeModels
from hands.voice.wakeword import HEY_HANDS


def unused_gallery() -> Gallery:
    """A gallery no request in these tests reads: the page's own routes are tested in test_gallerypage, and the one check
    that the phone's server mounts them is made on the port below."""
    return Gallery(voices=Mock(), modes=Mock(), desk=Mock(), own=Mock(), switches=Mock(), wake=HEY_HANDS)


def unused_wake(home: Home) -> tuple[WakeModels, PinnedCache]:
    """The wake word's models and runtime no request in these tests reads: the routes that serve them are tested in test_phonewake."""
    return WakeModels(home.wake_word, SYSTEM), PinnedCache(home.onnx_runtime, SYSTEM)


TOKEN = "the-phones-token"
PAGE_RATE = 48000
# Twenty milliseconds of the page's microphone, as one message: loud, then the same length of silence.
LOUD = (np.full(PAGE_RATE // 50, 8000, dtype=np.int16)).tobytes()


@dataclass
class Page:
    """What the phone's page does, done by aiortc: a channel for its microphone and button, and an ear for hands."""

    peer: RTCPeerConnection
    channel: RTCDataChannel
    played: list[AudioFrame]
    told: list[object]
    opened: asyncio.Event

    def send(self, said: bytes | str) -> None:
        self.channel.send(said)


# The page every call is from unless a test names another.
FIRST = Asked("the first page", "take")


async def a_page(asked: Asked, bell: Doorbell) -> tuple[Page, Offer]:
    peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
    peer.addTransceiver("audio", direction="recvonly")
    channel = peer.createDataChannel("talk", ordered=True)
    page = Page(peer, channel, [], [], asyncio.Event())
    channel.on("open", page.opened.set)
    channel.on("message", bell.after(page.told.append))

    # Held here, so each listener task keeps a reference for as long as the page's peer lives.
    listening: list[asyncio.Future[None]] = []

    @peer.on("track")
    def heard(track: MediaStreamTrack) -> None:
        async def listen() -> None:
            while True:
                bell.after(page.played.append)(await track.recv())

        listening.append(asyncio.ensure_future(listen()))

    await peer.setLocalDescription(await peer.createOffer())
    return page, Offer(peer.localDescription.sdp, "offer", PAGE_RATE, asked)


async def answered(phone: Phone, offer: Offer, remote: str, clock: Clock = SYSTEM) -> RTCSessionDescription:
    """hands' answer to an offer it takes."""
    match await phone.answer(offer, remote, begun(clock)):
        case RTCSessionDescription() as answer:
            return answer
        case declined:
            pytest.fail(f"hands declined the offer: {declined}")


def calls(recorded: list[Entry]) -> list[WideEvent]:
    """Each call's one event, as each ended."""
    return events(recorded, "phone.call")


def left(event: WideEvent) -> CallLeft:
    """How the call `event` is the event of ended, where it was up."""
    match event.facts["ended"]:
        case CallLeft() as ended:
            return ended
        case ended:
            pytest.fail(f"the call was not up as it ended: {ended}")


@dataclass
class Call:
    phone: Phone
    floor_control: FloorControl
    page: Page
    recorded: list[Entry]
    # The pipeline's input, from the gate's first write on: each write and each frame, in order.
    received: asyncio.Queue[GateWritten | GatedAudio]
    # Rung by everything a test waits on: what hands records, what the pipeline receives, what the page is told and plays.
    bell: Doorbell

    async def until(self, done: Callable[[], bool]) -> None:
        await self.bell.until(done)

    async def through(self, written: Callable[[Gate], bool]) -> list[GateWritten | GatedAudio]:
        """What the pipeline received that the test has not yet read, up to and with the first gate write `written` holds
        of. The gate's writes and the frames arrive in the order the gate took them, so every frame taken before that
        write is in what this returns, however late the task forwarding them hands them on: an absence is read up to a
        write the test made after what it says was not heard."""
        received = list[GateWritten | GatedAudio]()
        while not (received and isinstance(last := received[-1], GateWritten) and written(last.gate)):
            received.append(await self.received.get())
        return received


async def at_once() -> None:
    """Each frame and gate write handed on to the pipeline as it comes."""


@asynccontextmanager
async def calling(
    clock: Clock = SYSTEM, handed_on: Callable[[], Awaitable[object]] = at_once
) -> AsyncGenerator[Call, None]:
    """A call up, hands at the phone, ended as the block ends; each of the pipeline's inputs
    handed on once `handed_on` returns, as a loaded machine's forwarding task may hand it on late."""
    bell, recorded = Doorbell(), list[Entry]()
    # [LAW:one-source-of-truth] the gate and the phone write one record, as the daemon runs them.
    record = bell.after(recorded.append)
    floor_control = FloorControl(SYSTEM, record)
    phone = Phone(
        clock,
        floor_control,
        audio_in_sample_rate=16000,
        audio_out_sample_rate=24000,
        record=record,
        speaking=lambda: False,
    )
    received: asyncio.Queue[GateWritten | GatedAudio] = asyncio.Queue()

    async def kept(item: GateWritten | GatedAudio) -> None:
        await handed_on()
        await received.put(item)
        bell.ring()

    async with consuming(floor_control, kept):
        page = await connected(phone, FIRST, bell, "192.168.7.20", clock)
        try:
            yield Call(phone, floor_control, page, recorded, received, bell)
        finally:
            await page.peer.close()
            await phone.stop()


@pytest.fixture
async def call() -> AsyncGenerator[Call, None]:
    async with calling() as up:
        yield up


@pytest.mark.outside
async def test_a_call_puts_hands_at_the_phone(call: Call) -> None:
    assert call.floor_control.gate.place == "phone"
    # A call's one event is written as it ends.
    assert calls(call.recorded) == []


@pytest.mark.outside
async def test_the_moves_a_call_makes_are_part_of_its_trace() -> None:
    recorded: list[Entry] = []
    floor_control = FloorControl(SYSTEM, recorded.append)
    phone = Phone(
        SYSTEM,
        floor_control,
        audio_in_sample_rate=16000,
        audio_out_sample_rate=24000,
        record=recorded.append,
        speaking=lambda: False,
    )
    page, offer = await a_page(FIRST, Doorbell())
    await page.peer.setRemoteDescription(await answered(phone, offer, "192.168.7.20"))
    await patiently(lambda: floor_control.gate.place == "phone", lambda: floor_control.gate.place)
    page.channel.close()
    await patiently(lambda: floor_control.gate.place == "desk", lambda: floor_control.gate.place)
    [made] = calls(recorded)
    moves = [(move.facts["after"], move.trace_id, move.parent_id) for move in events(recorded, "place.moved")]
    assert moves == [("phone", made.trace_id, made.span_id), ("desk", made.trace_id, made.span_id)]
    await page.peer.close()
    await phone.stop()


@pytest.mark.outside
async def test_a_turn_holds_what_was_said_while_the_button_was_down_and_nothing_else(call: Call) -> None:
    script: list[bytes | str] = [LOUD, "press", LOUD, LOUD, "release", LOUD]
    for said in [*script, "press"]:
        call.page.send(said)
    frames = captured_under(await call.through(closing_press(script)))
    # Each message is resampled to the pipeline's rate and delivered behind the button's write as it stood when the
    # message arrived: the order of the pipeline's input is the order the page sent it in.
    states = [(gate.state, any(frame.audio)) for gate, frame in frames]
    down = [loud for state, loud in states if state == "down"]
    assert down
    assert all(down)
    assert all(not loud for state, loud in states if state == "up")
    first_down, last_down = (
        [state for state, _ in states].index("down"),
        len(states) - 1 - [state for state, _ in states][::-1].index("down"),
    )
    assert all(state == "up" for state, _ in states[:first_down])
    assert all(state == "up" for state, _ in states[last_down + 1 :])
    assert all(frame.sample_rate == 16000 for _, frame in frames)
    assert [call.phone.moves.get_nowait() for _ in range(3)] == ["start", "stop", "start"]


@pytest.mark.outside
async def test_the_desk_cannot_end_a_turn_held_at_the_phone(call: Call) -> None:
    call.page.send("press")
    await call.until(lambda: call.floor_control.gate.state == "down")
    assert call.floor_control.move("disarm", "push-to-talk") == ()  # a Shift typed at the desk
    assert (call.floor_control.gate.state, call.floor_control.gate.place) == ("down", "phone")


@pytest.mark.outside
async def test_what_hands_says_is_played_on_the_phone(call: Call) -> None:
    speech = (np.full(24000 // 10, 6000, dtype=np.int16)).tobytes()  # 100 ms at the played rate
    await call.phone.play(speech)
    await call.until(lambda: any(np.abs(frame.to_ndarray()).max() > 1000 for frame in call.page.played))


# Every line of the transcript there is, as the page is told it.
LINES: list[Line] = [
    Heard("Is the parser fixed?"),
    Saying("It is.", 15.0),
    Spoken(),
    Saying("Its tests pass.", 12.5),
    BargeIn(),
]
# All a turn answered from the phone tells the page, in its order: the clip its press opened, as the gate's first turn,
# released, and the turn's milestones.
PRESSED = Clip(3, "phone push-to-talk")
MILESTONES = cast(tuple[Milestone, ...], get_args(Milestone))
TOLD: list[Told] = [
    ClipOpened(PRESSED, 0),
    ClipReleased(PRESSED),
    ClipDiscarded(PRESSED),
    *(ClipMilestone(PRESSED, name) for name in MILESTONES),
]


@pytest.mark.outside
async def test_the_page_is_told_each_milestone_of_its_turn_and_each_line_of_the_transcript_and_the_call_counts_them(
    call: Call,
) -> None:
    call.page.send("press")
    await call.until(lambda: call.floor_control.gate.state == "down")
    for told in TOLD:
        call.phone.tell(told)
    for line in LINES:
        call.phone.tell(line)
    await call.until(lambda: len(call.page.told) == len(TOLD) + len(LINES))
    assert [json.loads(cast(str, told)) for told in call.page.told] == [
        {"kind": "opened", "press": 1, "clip": 3},
        {"kind": "milestone", "milestone": "released", "clip": 3, "place": "phone"},
        {"kind": "milestone", "milestone": "discarded", "clip": 3},
        *({"kind": "milestone", "milestone": milestone, "clip": 3} for milestone in MILESTONES),
        {"kind": "heard", "text": "Is the parser fixed?"},
        {"kind": "saying", "text": "It is.", "chars_per_sec": 15.0},
        {"kind": "spoken"},
        {"kind": "saying", "text": "Its tests pass.", "chars_per_sec": 12.5},
        {"kind": "bargein"},
    ]
    await call.phone.stop()
    [event] = calls(call.recorded)
    assert (left(event).told, left(event).lines) == (len(TOLD), len(LINES))


@pytest.mark.outside
async def test_each_press_is_told_the_clip_of_the_turn_it_opened_whenever_that_clip_is_told_and_no_other(
    call: Call,
) -> None:
    """A tap, and a press made before the tap's clip is told: each is bound to the gate's turn it opened as it arrived."""
    for said in ["press", "release", "press"]:
        call.page.send(said)
    await call.until(lambda: call.floor_control.gate.turn == 1 and call.floor_control.gate.state == "down")
    for told in [
        ClipOpened(Clip(8, "push-to-talk"), 7),
        ClipOpened(Clip(5, "phone push-to-talk"), 1),
        ClipOpened(Clip(4, "phone push-to-talk"), 0),
    ]:
        call.phone.tell(told)
    await call.until(lambda: len(call.page.told) == 2)
    assert [json.loads(cast(str, told)) for told in call.page.told] == [
        {"kind": "opened", "press": 2, "clip": 5},
        {"kind": "opened", "press": 1, "clip": 4},
    ]


@pytest.mark.outside
async def test_each_press_is_answered_once_under_its_own_number_as_opened_or_as_unopened_with_why(call: Call) -> None:
    for said in ["press", "release", "press"]:
        call.page.send(said)
    await call.until(lambda: call.floor_control.gate.turn == 1 and call.floor_control.gate.state == "down")
    unopened = TurnUnopened(0)
    for told in [
        unopened,
        unopened,
        ClipOpened(Clip(5, "phone push-to-talk"), 1),
        ClipOpened(Clip(5, "phone push-to-talk"), 1),
        TurnUnopened(1),
    ]:
        call.phone.tell(told)
    await call.until(lambda: len(call.page.told) == 2)
    # A turn that is not one of the page's presses, the desk's, is nothing of the page's.
    call.phone.tell(TurnUnopened(7))
    await call.phone.stop()
    assert [json.loads(cast(str, told)) for told in call.page.told] == [
        {"kind": "unopened", "press": 1, "reason": "unheard", "why": UNHEARD},
        {"kind": "opened", "press": 2, "clip": 5},
    ]


@pytest.mark.outside
async def test_a_press_and_release_with_no_audio_between_them_are_answered_unopened_and_the_next_press_under_its_own_number(
    call: Call,
) -> None:
    async with hearing(call, SYSTEM, Scripted([None])):
        # The turn nothing was heard in is made by the order of the page's messages: no audio is sent between its two buttons.
        for said in [
            silence_message(960),
            "press",
            "release",
            silence_message(960),
            "press",
            LOUD,
            "release",
            silence_message(960),
        ]:
            call.page.send(said)
        await call.until(lambda: len(call.page.told) >= 4)
    assert [json.loads(cast(str, told)) for told in call.page.told] == [
        {"kind": "unopened", "press": 1, "reason": "unheard", "why": UNHEARD},
        {"kind": "opened", "press": 2, "clip": 1},
        {"kind": "milestone", "milestone": "released", "clip": 1, "place": "phone"},
        {"kind": "milestone", "milestone": "no words", "clip": 1},
    ]


@pytest.mark.outside
async def test_a_clip_thrown_away_is_told_discarded_naming_it_and_never_released(call: Call) -> None:
    async with hearing(call, SYSTEM, Scripted([None])) as heard:
        for said in [silence_message(960), "press", LOUD]:
            call.page.send(said)
        await call.until(
            lambda: any(gate.state == "down" and any(frame.audio) for gate, frame in captured_under(heard.given))
        )
        call.floor_control.end(call.floor_control.gate.turn, "drop", "phone push-to-talk")
        call.page.send(silence_message(960))
        await call.until(lambda: len(call.page.told) == 2)
    assert [json.loads(cast(str, told)) for told in call.page.told] == [
        {"kind": "opened", "press": 1, "clip": 1},
        {"kind": "milestone", "milestone": "discarded", "clip": 1},
    ]


async def test_a_milestone_with_no_call_up_is_told_to_nobody() -> None:
    """A turn taken at the desk passes the same milestones, and no page is waiting on it."""
    phone = Phone(
        SYSTEM,
        FloorControl(SYSTEM, lambda _: None),
        audio_in_sample_rate=16000,
        audio_out_sample_rate=24000,
        record=lambda _: None,
        speaking=lambda: False,
    )
    phone.tell(ClipReleased(Clip(1, "push-to-talk")))


def test_a_press_is_answered_with_the_clip_its_turn_opened_or_with_why_it_opened_none() -> None:
    assert answer(2, ClipOpened(Clip(5, "phone push-to-talk"), 1)) == Opened(2, 5)
    assert answer(1, TurnUnopened(0)) == Unopened(1, "unheard")


@pytest.mark.outside
async def test_the_page_hanging_up_puts_hands_back_at_the_desk_and_ends_what_was_playing(call: Call) -> None:
    call.page.send("press")
    await call.until(lambda: call.floor_control.gate.state == "down")
    playing = call.phone.play(bytes(24000 * 2 * 3))
    assert not playing.done()
    call.page.channel.close()
    await call.until(lambda: call.floor_control.gate.place == "desk")
    # The clip open at the phone is sent as it stands.
    assert (call.floor_control.gate.state, call.floor_control.gate.ended) == ("up", ("sent",))
    await playing
    [event] = calls(call.recorded)
    assert (event.outcome, event.parent_id, event.facts["remote"]) == ("ok", None, "192.168.7.20")
    ended = left(event)
    assert ended.reason == "hung up"
    assert 0 < ended.arrived_ms <= event.duration_ms
    # A call whose page was told nothing, held nothing back, and sent nothing unreadable says so: zero, written down.
    assert (ended.told, ended.lines, ended.held_back, ended.rejected) == (0, 0, 0, 0)


@pytest.mark.outside
async def test_a_newer_call_replaces_the_one_before_it_once_it_connects(call: Call) -> None:
    page, offer = await a_page(FIRST, Doorbell())
    answer = await answered(call.phone, offer, "100.66.66.10")
    # Answered, not yet connected: the call that is up is still the one hands is at.
    assert calls(call.recorded) == []
    await page.peer.setRemoteDescription(answer)
    await call.until(lambda: bool(calls(call.recorded)))
    [replaced] = calls(call.recorded)
    assert (replaced.outcome, replaced.facts["remote"], left(replaced).reason) == ("ok", "192.168.7.20", "replaced")
    assert call.floor_control.gate.place == "phone"
    await page.peer.close()


async def test_an_offer_that_never_connects_moves_nothing_and_is_let_go_of_by_the_next() -> None:
    floor_control, recorded = FloorControl(SYSTEM, lambda _: None), list[Entry]()
    phone = Phone(
        SYSTEM,
        floor_control,
        audio_in_sample_rate=16000,
        audio_out_sample_rate=24000,
        record=recorded.append,
        speaking=lambda: False,
    )
    unheard, offer = await a_page(FIRST, Doorbell())
    await phone.answer(offer, "192.168.7.21", begun(SYSTEM))  # its page never takes the answer
    assert floor_control.gate.place == "desk"
    assert recorded == []
    page, offer = await a_page(FIRST, Doorbell())
    await phone.answer(offer, "192.168.7.22", begun(SYSTEM))
    [older] = calls(recorded)
    assert (older.outcome, dict(older.facts)) == (
        "ok",
        {
            "remote": "192.168.7.21",
            "asked": FIRST,
            "client": ClientCall(FIRST.page, f"00-{older.trace_id}-{older.span_id}-01"),
            "ended": CallUnreached("replaced"),
        },
    )
    await phone.stop()
    [_, newer] = calls(recorded)
    assert (newer.outcome, dict(newer.facts)) == (
        "ok",
        {
            "remote": "192.168.7.22",
            "asked": FIRST,
            "client": ClientCall(FIRST.page, f"00-{newer.trace_id}-{newer.span_id}-01"),
            "ended": CallUnreached("stopped"),
        },
    )
    await unheard.peer.close()
    await page.peer.close()


class TestChannel(AsyncIOEventEmitter):
    __test__ = False

    def __init__(self) -> None:
        super().__init__()
        self.readyState = "open"
        self.transport = SimpleNamespace(transport=SimpleNamespace(state="connected"))
        self.sent: list[str] = []

    def send(self, message: str) -> None:
        self.sent.append(message)

    def close(self) -> None:
        self.readyState = "closed"
        _ = self.emit("close")


class TestPeer(AsyncIOEventEmitter):
    """The WebRTC event surface, with a gate before the remote description is ready."""
    __test__ = False

    def __init__(self, *, held: bool = False) -> None:
        super().__init__()
        self.entered = asyncio.Event()
        self.released = asyncio.Event()
        if not held:
            self.released.set()
        self.localDescription = RTCSessionDescription("local", "answer")
        self.connectionState = "new"
        self.iceConnectionState = "new"
        self.closes = 0
        self.channel = TestChannel()

    def addTrack(self, _track: MediaStreamTrack) -> None:
        pass

    async def setRemoteDescription(self, _: RTCSessionDescription) -> None:
        self.entered.set()
        await self.released.wait()

    async def createAnswer(self) -> RTCSessionDescription:
        return self.localDescription

    async def setLocalDescription(self, _: RTCSessionDescription) -> None:
        pass

    async def close(self) -> None:
        self.closes += 1
        self.connectionState = "closed"
        self.channel.close()
        _ = self.emit("connectionstatechange")

    def opened(self) -> None:
        self.connectionState = "connected"
        self.iceConnectionState = "completed"
        _ = self.emit("datachannel", self.channel)

    def failed(self) -> None:
        self.iceConnectionState = "failed"
        _ = self.emit("iceconnectionstatechange")


def install_peers(monkeypatch: pytest.MonkeyPatch, *peers: TestPeer) -> None:
    remaining = iter(peers)

    def new_peer(_config: RTCConfiguration) -> TestPeer:
        return next(remaining)

    monkeypatch.setattr(phone_module, "RTCPeerConnection", new_peer)


async def test_only_the_latest_eligible_offer_can_open_after_reordered_negotiation(monkeypatch: pytest.MonkeyPatch) -> None:
    clock, bell, record = VirtualClock(), Doorbell(), list[Entry]()
    floor = FloorControl(clock, bell.after(record.append))
    phone = Phone(clock, floor, 16000, 24000, bell.after(record.append), lambda: False)
    current, older, newest = TestPeer(), TestPeer(held=True), TestPeer()
    install_peers(monkeypatch, current, older, newest)
    dialing: Calls = phone
    offer = Offer("remote", "offer", PAGE_RATE, FIRST)
    await dialing.answer(offer, "current", begun(clock))
    current.opened()
    await bell.until(lambda: floor.gate.place == "phone")
    first_call = floor.gate.phone_call
    pending = asyncio.ensure_future(dialing.answer(offer, "older", begun(clock)))
    try:
        await older.entered.wait()
        assert await dialing.answer(Offer("remote", "offer", PAGE_RATE, Asked("other page", "resume")), "other", begun(clock)) == CallDeclined()
        assert isinstance(await dialing.answer(offer, "newest", begun(clock)), RTCSessionDescription)
        older.released.set()
        assert await pending == CallDeclined("replaced")
        assert older.closes == 1 and newest.closes == 0 and current.closes == 0
        assert floor.gate.phone_call == first_call

        newest.opened()
        await bell.until(lambda: floor.gate.phone_call != first_call)
        assert floor.gate.place == "phone"
        assert [(event.facts["remote"], event.facts["ended"].reason) for event in calls(record)
                if isinstance(event.facts["ended"], (CallLeft, CallUnreached))] == [
            ("older", "replaced"), ("current", "replaced"),
        ]
    finally:
        older.released.set()
        _ = await pending
        await phone.stop()


async def test_a_replaced_page_cannot_resume_after_the_successor_hangs_up(monkeypatch: pytest.MonkeyPatch) -> None:
    clock, bell, record = VirtualClock(), Doorbell(), list[Entry]()
    floor = FloorControl(clock, bell.after(record.append))
    phone = Phone(clock, floor, 16000, 24000, bell.after(record.append), lambda: False)
    first, second, manual = TestPeer(), TestPeer(), TestPeer()
    install_peers(monkeypatch, first, second, manual)
    dialing: Calls = phone
    offer = Offer("remote", "offer", PAGE_RATE, FIRST)
    await dialing.answer(offer, "first", begun(clock))
    first.opened()
    await bell.until(lambda: floor.gate.place == "phone")
    original = floor.gate.phone_call
    assert original is not None
    await dialing.answer(Offer("remote", "offer", PAGE_RATE, Asked("new page", "take")), "second", begun(clock))
    second.opened()
    await bell.until(lambda: floor.gate.phone_call != original)
    second.channel.close()
    assert floor.gate.place == "desk"
    stale = Offer("remote", "offer", PAGE_RATE, Asked(FIRST.page, "resume"), resume_from=original.call)
    assert await dialing.answer(stale, "stale", begun(clock)) == CallDeclined("replaced")
    assert floor.gate.place == "desk"
    assert isinstance(await dialing.answer(offer, "new take", begun(clock)), RTCSessionDescription)
    manual.opened()
    await bell.until(lambda: floor.gate.place == "phone")
    await phone.stop()


async def test_a_fresh_paired_client_can_auto_connect_again_to_an_idle_hub(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = VirtualClock()
    floor = FloorControl(clock, lambda _: None)
    phone = Phone(clock, floor, 16000, 24000, lambda _: None, lambda: False)
    previous, fresh = TestPeer(), TestPeer()
    install_peers(monkeypatch, previous, fresh)
    dialing: Calls = phone
    grant = Grant("paired")
    for page, peer in (("first app process", previous), ("new app process", fresh)):
        offer = Offer("remote", "offer", PAGE_RATE, Asked(page, "resume", "same device"))
        assert isinstance(await dialing.answer(offer, "native client", begun(clock), grant=grant), RTCSessionDescription)
        peer.opened()
        assert floor.gate.place == "phone"
        peer.channel.close()
        assert floor.gate.place == "desk"
    await settled()
    assert previous.closes == fresh.closes == 1


async def test_ice_failure_before_an_answer_retires_only_that_offer(monkeypatch: pytest.MonkeyPatch) -> None:
    clock, record = VirtualClock(), list[Entry]()
    floor = FloorControl(clock, record.append)
    phone = Phone(clock, floor, 16000, 24000, record.append, lambda: False)
    peer = TestPeer(held=True)
    install_peers(monkeypatch, peer)
    dialing: Calls = phone
    pending = asyncio.ensure_future(dialing.answer(Offer("remote", "offer", PAGE_RATE, FIRST), "phone", begun(clock)))
    await peer.entered.wait()
    peer.failed()
    assert peer.closes == 0
    peer.released.set()
    assert await pending == CallDeclined("unavailable")
    assert peer.closes == 1
    assert floor.gate.place == "desk"
    [event] = calls(record)
    assert event.facts["ended"] == CallUnreached("failed", "ICE failed")


async def test_a_channel_already_closed_at_delivery_leaves_no_pending_call(monkeypatch: pytest.MonkeyPatch) -> None:
    clock, record = VirtualClock(), list[Entry]()
    floor = FloorControl(clock, record.append)
    phone = Phone(clock, floor, 16000, 24000, record.append, lambda: False)
    peer = TestPeer()
    install_peers(monkeypatch, peer)
    dialing: Calls = phone
    assert isinstance(await dialing.answer(Offer("remote", "offer", PAGE_RATE, FIRST), "phone", begun(clock)),
                      RTCSessionDescription)
    peer.channel.close()
    peer.opened()
    await settled()
    assert floor.gate.place == "desk"
    assert peer.closes == 1
    [event] = calls(record)
    assert event.facts["ended"] == CallUnreached("hung up", "channel closed")


class MemoryPhone(Phone):
    async def connect_channel(self, call: phone_module.Call, channel: RTCDataChannel) -> None:
        self._offered = call
        if (closing := self._arrive(call, channel)) is not None:
            await closing


class ResponseBody(Protocol):
    def read(self) -> Awaitable[bytes]: ...


async def session_description(body: ResponseBody) -> RTCSessionDescription:
    accepted = Payload.parse(await body.read())
    return RTCSessionDescription(accepted.text("sdp"), accepted.text("type"))


async def memory_call(
    phone: MemoryPhone,
    clock: Clock,
    device: str,
    messages: Callable[[str], None],
    *,
    synthesizes: bool = False,
    recognizes: bool = False,
    retires: bool = False,
    arms: bool = False,
    drains: bool = False,
) -> phone_module.Call:
    began = begun(clock)
    asked = Asked("tab", "take", device, synthesizes, recognizes, retires, arms, drains)
    peer, channel = Mock(spec=RTCPeerConnection), Mock(spec=RTCDataChannel)
    peer.close = AsyncMock()
    channel.readyState = "open"
    channel.bufferedAmount = 0
    channel.send = messages
    call = phone_module.Call(
        peer, phone_module.Outbound(clock, 24000), AudioResampler(), 16000, "memory", asked, began
    )
    await phone.connect_channel(call, channel)
    return call


@pytest.mark.parametrize(
    ("released", "wake"),
    [
        pytest.param(True, False, id="release then disconnect"),
        pytest.param(False, False, id="replacement sends the clip"),
        pytest.param(False, True, id="wake uses hub even with client recognition"),
    ],
)
async def test_a_phone_clip_reaches_hub_transcription_after_its_call_is_gone(released: bool, wake: bool) -> None:
    clock = VirtualClock()
    floor = FloorControl(clock, lambda _: None)
    phone = MemoryPhone(clock, floor, 16000, 24000, lambda _: None, lambda: False)
    hub = Scripted(["the recorded words"])
    recognizer = phone.recognizer(hub)
    entering: asyncio.Future[tuple[Clip, Sound]] = asyncio.get_running_loop().create_future()
    proceed: asyncio.Future[None] = asyncio.get_running_loop().create_future()

    class Delayed:
        async def transcribed(self, clip: Clip, sound: Sound) -> str | None:
            entering.set_result((clip, sound))
            await proceed
            return await recognizer.transcribed(clip, sound)

    async with rigged(Delayed(), clock=clock) as rig:
        async with consuming(floor, enqueue(rig.run.worker)):
            first = await memory_call(phone, clock, "first phone", lambda _: None, recognizes=wake)
            original = first.asked.on_call(first.began)
            audio = b"\x00\x1f" * 320
            try:
                if wake:
                    phone.hear(first, phone_module.ModeSet("wake word"))
                    phone.hear(first, phone_module.Wake(0.9))
                else:
                    phone.hear(first, "start")
                phone.hear(first, phone_module.Pcm(audio))
                if released:
                    phone.hear(first, "stop")
                    _ = await entering
                    await phone.stop()
                else:
                    _ = await memory_call(phone, clock, "second phone", lambda _: None, recognizes=True)
                clip, captured = await entering
                assert clip.opener == ("phone wake word" if wake else "phone push-to-talk")
                assert clip.reply_to == original
                assert captured.cancelled == audio
                assert floor.gate.phone_call != original
                proceed.set_result(None)
                await rig.until(lambda: ("resolved", clip.number) in rig.seen.seen)
                assert hub.given == [captured]
            finally:
                await phone.stop()


async def test_a_replacement_call_cannot_supply_words_for_an_old_client_recognition_clip() -> None:
    clock = VirtualClock()
    floor = FloorControl(clock, lambda _: None)
    phone = MemoryPhone(clock, floor, 16000, 24000, lambda _: None, lambda: False)
    hub = Scripted([])
    recognizer = phone.recognizer(hub)
    first = await memory_call(phone, clock, "one phone", lambda _: None, recognizes=True)
    previous = Clip(5, "phone push-to-talk", first.asked.on_call(first.began), client_recognizes=True)
    try:
        current = await memory_call(phone, clock, "one phone", lambda _: None, recognizes=True)
        owned = Clip(5, "phone push-to-talk", current.asked.on_call(current.began), client_recognizes=True)
        phone.hear(current, "start")
        phone.tell(ClipOpened(owned, floor.gate.turn), owned.reply_to)
        phone.hear(current, "stop")
        phone.hear(current, phone_module.ClientWords(1, 5, "the replacement's words"))
        sound = Sound(b"", b"", None)
        assert await recognizer.transcribed(previous, sound) is None
        assert await recognizer.transcribed(owned, sound) == "the replacement's words"
        assert hub.given == []
    finally:
        await phone.stop()


@pytest.mark.parametrize("next_device", ["other Mac", "first Mac"])
async def test_a_late_reply_cannot_cross_into_the_replacement_call(next_device: str) -> None:
    clock, recorded = VirtualClock(), list[Entry]()
    floor = FloorControl(clock, recorded.append)
    phone = MemoryPhone(
        clock,
        floor,
        audio_in_sample_rate=16000,
        audio_out_sample_rate=24000,
        record=recorded.append,
        speaking=lambda: False,
    )

    first_channel, second_channel = list[str](), list[str]()
    a = await memory_call(phone, clock, "first Mac", first_channel.append)
    first = a.asked.on_call(a.began)
    assert floor.gate.phone_call == first
    queued = phone.play_for(first, bytes(960))
    phone.tell(Heard("A asked"), first)
    b = await memory_call(phone, clock, next_device, second_channel.append)
    second, track = b.asked.on_call(b.began), b.outbound
    try:
        assert not await queued
        assert second.call != first.call
        assert phone.call_for(first.call) is None
        assert phone.call_for(second.call) == second
        phone.tell(Saying("A's answer", 15), first)
        assert not await phone.play_for(first, bytes(960))
        assert second_channel == []
        assert len(first_channel) == 1
        phone.tell(Saying("B's answer", 15), second)
        sent = phone.play_for(second, b"\x01\x00" * 480)
        frame = await track.recv()
        assert await sent
        assert frame.samples == 480
        assert json.loads(second_channel[0])["text"] == "B's answer"
    finally:
        await phone.stop()


class _WritesPhoneAudio(Protocol):
    def write_audio_frame(self, frame: OutputAudioRawFrame) -> Awaitable[bool]: ...


async def test_cancelled_phone_audio_is_released_before_the_track_resumes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(phone_module, "OUTBOUND_BACKLOG_SECONDS", 0.06)
    clock = VirtualClock()
    floor = FloorControl(clock, lambda _: None)
    phone = MemoryPhone(clock, floor, 16000, 24000, lambda _: None, lambda: False)
    call = await memory_call(phone, clock, "browser", lambda _: None)
    speaker: _WritesPhoneAudio = RoutedSpeaker(
        TransportParams(audio_out_enabled=True), floor, phone, lambda _: None, clock
    )
    track = call.outbound
    try:
        # A stalled peer takes none of the first send and only the first frame of the second.
        for sample in (1, 2):
            interrupted = asyncio.ensure_future(
                speaker.write_audio_frame(OutputAudioRawFrame(sample.to_bytes(2, "little") * 960, 24000, 1))
            )
            await settled()
            assert not interrupted.done()
            if sample == 2:
                played = await track.recv()
                assert bytes(played.planes[0])[:960] == b"\x02\x00" * 480
            assert interrupted.cancel()
            with pytest.raises(asyncio.CancelledError):
                await interrupted

        destination = call.asked.on_call(call.began)
        assert phone.call_for(destination.call) == destination
        first = phone.play_for(destination, b"\x03\x00" * 481)
        second = phone.play_for(destination, b"\x04\x00" * 480)
        assert not first.done()
        assert not second.done()

        clock.advance(0.021)
        frame = await track.recv()
        assert bytes(frame.planes[0])[:960] == b"\x03\x00" * 480
        assert not first.done()
        clock.advance(0.021)
        tail = await track.recv()
        assert bytes(tail.planes[0])[:960] == b"\x03\x00" + bytes(958)
        assert await first
        assert not second.done()
        clock.advance(0.021)
        fresh = await track.recv()
        assert bytes(fresh.planes[0])[:960] == b"\x04\x00" * 480
        assert await second
    finally:
        await phone.stop()


async def test_unawaited_phone_cues_respect_the_playback_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(phone_module, "OUTBOUND_BACKLOG_SECONDS", 0.24)
    clock = VirtualClock()
    floor = FloorControl(clock, lambda _: None)
    phone = MemoryPhone(clock, floor, 16000, 24000, lambda _: None, lambda: False)
    call = await memory_call(phone, clock, "browser", lambda _: None)
    speaker = RoutedSpeaker(TransportParams(audio_out_enabled=True), floor, phone, lambda _: None, clock)
    speaker._sample_rate = 24000
    track = call.outbound
    destination = call.asked.on_call(call.began)
    try:
        assert speaker.cue(OPENED) == "phone"
        pending = speaker.cue(SENT, destination)
        assert isinstance(pending, asyncio.Future)
        for _ in range(4):
            assert speaker.cue(OPENED) == "undelivered"
        assert speaker.cue(OPENED, destination) == "undelivered"
        assert track.readyState == "live"
        sounded_at = speaker.sounded_at
        clock.advance(0.01)
        writes: _WritesPhoneAudio = speaker
        assert not await writes.write_audio_frame(OutputAudioRawFrame(b"\x01\x00" * 480, 24000, 1))
        assert speaker.sounded_at == sounded_at

        for _ in range(6):
            assert (await track.recv()).samples == 480
            clock.advance(0.021)
        assert speaker.cue(OPENED) == "phone"
        assert not await phone.play(bytes(2 * 24000))
    finally:
        await phone.stop()
    assert not await pending


async def test_a_client_view_belongs_to_the_human_action_its_call_and_the_reporting_host() -> None:
    clock = VirtualClock()
    floor = FloorControl(clock, lambda _: None)
    registry = HostRegistry()
    west, east = host_name("west"), host_name("east")
    session = HostSession(SessionId("shared"), Path("/code/project"), "review", AtWork())
    admitted = {west, east}
    views = ClientViews(registry, lambda host, _: host in admitted, lambda: floor.gate.phone_call, clock)
    phone = MemoryPhone(clock, floor, 16000, 24000, lambda _: None, lambda: False, views.opened)

    def click_west() -> phone_module.Said:
        from hands.sessions.overview import overview

        row = next(
            row for row in overview(registry.snapshot(), include_quiet=True)["sessions"] if row["ref"]["host"] == west
        )
        return parse_said(
            json.dumps({"kind": "session_opened", **row["ref"], "membership": row["membership"]}), PAGE_RATE
        )

    west_snapshot = HostSnapshot((session,))
    registry.reported(HostReport(west, HostOrder(1, 0), clock.wall(), west_snapshot))
    opened = click_west()
    first = await memory_call(phone, clock, "tablet", lambda _: None)
    call = first.asked.on_call(first.began)
    expected = ClientSessionOpened(west, session.id, "project, review", clock.wall().isoformat())
    try:
        assert isinstance(views.front(call), FrontUnread)
        phone.hear(first, opened)
        assert views.front(call) == expected
        registry.reported(HostReport(west, HostOrder(1, 1), clock.wall(), west_snapshot))
        assert views.front(call) == expected
        registry.reported(HostReport(east, HostOrder(2, 0), clock.wall(), HostSnapshot((session,))))
        floor.move("start", "push-to-talk")
        assert views.front(call) == expected
        second = await memory_call(phone, clock, "tablet", lambda _: None)
        replacement = second.asked.on_call(second.began)
        phone.hear(first, opened)
        assert isinstance(views.front(call), FrontUnread)
        assert isinstance(views.front(replacement), FrontUnread)
        phone.hear(second, opened)
        assert views.front(replacement) == expected
        admitted.remove(west)
        assert isinstance(views.front(replacement), FrontUnread)
        registry.lost(west, 1, dropped("went offline"))
        admitted.add(west)
        assert isinstance(views.front(replacement), FrontUnread)
        registry.reported(HostReport(west, HostOrder(3, 0), clock.wall(), west_snapshot))
        assert isinstance(views.front(replacement), FrontUnread)
        phone.hear(second, opened)
        assert isinstance(views.front(replacement), FrontUnread)
        phone.hear(second, click_west())
        assert views.front(replacement) == expected
        registry.reported(HostReport(west, HostOrder(3, 1), clock.wall(), HostSnapshot(())))
        assert isinstance(views.front(replacement), FrontUnread)
        registry.reported(HostReport(west, HostOrder(3, 2), clock.wall(), west_snapshot))
        assert isinstance(views.front(replacement), FrontUnread)
        phone.hear(second, click_west())
        registry.reported(HostReport(west, HostOrder(3, 3), clock.wall(), SessionEnded(session.id)))
        assert isinstance(views.front(replacement), FrontUnread)
    finally:
        await phone.stop()


async def test_only_the_call_that_spoke_the_sentence_can_acknowledge_its_playback() -> None:
    clock, recorded = VirtualClock(), list[Entry]()
    floor = FloorControl(clock, recorded.append)
    phone = MemoryPhone(
        clock,
        floor,
        audio_in_sample_rate=16000,
        audio_out_sample_rate=24000,
        record=recorded.append,
        speaking=lambda: False,
    )
    client: ClientVoice = phone
    messages = asyncio.Queue[str]()
    first = await memory_call(phone, clock, "first", messages.put_nowait, synthesizes=True)
    destination = first.asked.on_call(first.began)
    try:
        ready = client.speech_on_client(destination, "ready", "turn one")
        assert ready is not None
        task = asyncio.ensure_future(ready())
        message = await messages.get()
        said = Payload.parse(message.encode())
        assert (said.text("kind"), said.text("text"), said.text("turn")) == ("speak", "ready", "turn one")
        played = parse_said(
            json.dumps({"kind": "played", "utterance": said.text("utterance"), "seconds": 0.8}), PAGE_RATE
        )
        phone.hear(first, played)
        assert await task == "played"
        one_more = client.speech_on_client(destination, "one more", "turn one")
        assert one_more is not None
        task = asyncio.ensure_future(one_more())
        await messages.get()
        late = client.speech_on_client(destination, "late", "turn one")
        assert late is not None
        second = await memory_call(phone, clock, "second", messages.put_nowait, synthesizes=True)
        phone.hear(second, played)
        assert await task == "undelivered"
        assert await late() == "undelivered"
        assert messages.empty()
        playback = [entry for entry in recorded if isinstance(entry, WideEvent) and entry.event == "client.playback"]
        assert [(e.outcome, e.facts["played_s"]) for e in playback] == [("ok", 0.8), ("failed", None), ("failed", None)]
        assert all(e.facts["client"] == destination and e.facts["turn"] == "turn one" for e in playback)
    finally:
        await phone.stop()


async def test_a_native_client_hears_the_selected_voice_in_ordinary_playback_and_after_reconnecting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    hub_tail_queued = asyncio.Event()

    class ObservedSpeaker(RoutedSpeaker):
        @override
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if isinstance(frame, Made):
                hub_tail_queued.set()

    class HubModel:
        sample_rate = 24000

        def get_state_for_audio_prompt(self, voice: str) -> str:
            return voice

        def generate_audio_stream(self, voice: str, _text: str, **_: object) -> Iterator[torch.Tensor]:
            level = {DEFAULT: 1.0, "mary": -1.0}[voice]
            yield torch.full((480,), level)

    class Delivery(Protocol):
        def deliver(self, line: Labelled) -> Awaitable[LineDelivery]: ...

    class VoiceSelection(Protocol):
        def use(self, voice: Chosen, *, confirm: bool = False) -> Awaitable[None]: ...
        def preview(self, voice: Chosen, line: str) -> Awaitable[Chosen]: ...

    class Messages(Protocol):
        def get(self) -> Awaitable[str]: ...

    def load_model(**_: object) -> HubModel:
        return HubModel()

    def cached(_voice: Chosen) -> asyncio.Future[None]:
        ready = asyncio.get_running_loop().create_future()
        ready.set_result(None)
        return ready

    async def message(queue: Messages, kind: str) -> Payload:
        received = Payload.parse((await queue.get()).encode())
        assert received.text("kind") == kind
        return received

    async def pcm(queue: Messages, sample: bytes) -> Payload:
        chunk = await message(queue, "pcm")
        play = await message(queue, "play")
        assert chunk.text("utterance") == play.text("utterance")
        sent = base64.b64decode(chunk.text("samples"))
        # The speaker pads the last chunk to its output frame size.
        assert len(sent) >= 960
        assert sent[:960] == sample * 480
        assert not any(sent[960:])
        return play

    def acknowledge(call: phone_module.Call, playback: Payload) -> None:
        phone.hear(call, phone_module.ClientPlayed(playback.text("utterance"), 0.02))

    monkeypatch.setattr(TTSModel, "load_model", load_model)
    clock = VirtualClock()
    floor = FloorControl(clock, lambda _: None)
    phone = MemoryPhone(clock, floor, 16000, 24000, lambda _: None, lambda: False)
    initial, reconnected = asyncio.Queue[str](), asyncio.Queue[str]()
    first = await memory_call(phone, clock, "native", initial.put_nowait, synthesizes=True, drains=True)
    address = ReplyAddress(first.asked.on_call(first.began), "turn")
    player = Player(lambda _: None, lambda: address)
    delivery: Delivery = player
    tts = hands_tts(clock, DEFAULT, phone)
    output = ObservedSpeaker(
        TransportParams(audio_out_enabled=True, audio_out_sample_rate=24000), floor, phone, lambda _: None, clock
    )
    home = Home(tmp_path)
    voices: VoiceSelection = Voices(home, player, cached, None, DEFAULT, SampleLines(home, Settings(None, Config())))
    try:
        async with running([player.lines, tts, output], [player.watching(tts, output)]) as run:
            for text in ("First on the client.", "Second on the client.", "Third on the client."):
                ordinary = asyncio.ensure_future(delivery.deliver(hands_says(text)))
                speak = await message(initial, "speak")
                assert speak.text("text") == text
                assert not ordinary.done()
                acknowledge(first, speak)
                assert await ordinary == "played"
            assert not run.errors

            choice = asyncio.ensure_future(voices.use(Voice("mary"), confirm=True))
            confirmation = await pcm(initial, b"\x01\x80")
            assert not choice.done()
            acknowledge(first, confirmation)
            await choice

            preview = asyncio.ensure_future(voices.preview(DEFAULT, "The default voice."))
            acknowledge(first, await pcm(initial, b"\xff\x7f"))
            assert await preview == "mary"

            ordinary = asyncio.ensure_future(delivery.deliver(hands_says("In the voice you chose.")))
            pending = await pcm(initial, b"\x01\x80")
            assert not ordinary.done()
            second = await memory_call(phone, clock, "native", reconnected.put_nowait, synthesizes=True, drains=True)
            acknowledge(second, pending)
            assert await ordinary == "undelivered"
            assert reconnected.empty()

            address = ReplyAddress(second.asked.on_call(second.began), "new turn")
            ordinary = asyncio.ensure_future(delivery.deliver(hands_says("Still your voice.")))
            current = await pcm(reconnected, b"\x01\x80")
            assert not ordinary.done()
            acknowledge(second, current)
            assert await ordinary == "played"

            await voices.use(DEFAULT)
            ordinary = asyncio.ensure_future(delivery.deliver(hands_says("Back to the default.")))
            speak = await message(reconnected, "speak")
            assert speak.text("text") == "Back to the default."
            assert not ordinary.done()
            acknowledge(second, speak)
            assert await ordinary == "played"

            ordinary = asyncio.ensure_future(delivery.deliver(hands_says("Interrupt this default reply.")))
            speak = await message(reconnected, "speak")
            hub_tail_queued.clear()
            preview = asyncio.ensure_future(voices.preview(Voice("mary"), "Waiting behind native speech."))
            await hub_tail_queued.wait()
            await run.worker.queue_frame(InterruptionFrame())
            retired = await message(reconnected, "retire")
            assert retired.text("utterance") == speak.text("utterance")
            assert await ordinary == "interrupted"
            with pytest.raises(InterruptedPreview):
                await preview
    finally:
        await phone.stop()


async def test_a_live_native_call_that_never_acknowledges_playback_releases_the_sentence() -> None:
    clock = VirtualClock()
    floor = FloorControl(clock, lambda _: None)
    recorded: list[Entry] = []
    phone = MemoryPhone(
        clock,
        floor,
        audio_in_sample_rate=16000,
        audio_out_sample_rate=24000,
        record=recorded.append,
        speaking=lambda: False,
    )
    messages = asyncio.Queue[str]()
    call = await memory_call(phone, clock, "phone", messages.put_nowait, synthesizes=True, retires=True)
    destination = call.asked.on_call(call.began)
    client: ClientVoice = phone
    try:
        play = client.speech_on_client(destination, "May I proceed?", "turn")
        assert play is not None
        speaking = asyncio.ensure_future(play())
        message = await messages.get()
        assert Payload.parse(message.encode()).text("kind") == "speak"
        clock.advance(60)
        assert await speaking == "undelivered"
        retired = Payload.parse((await messages.get()).encode())
        assert retired.text("kind") == "retire"
        assert retired.text("utterance") == Payload.parse(message.encode()).text("utterance")
        assert phone.call_for(destination.call) == destination
        assert any(
            isinstance(e, WideEvent) and e.event == "client.playback" and e.outcome == "failed" for e in recorded
        )
    finally:
        await phone.stop()


async def connected(
    phone: Phone, asked: Asked, bell: Doorbell, remote: str = "192.168.7.30", clock: Clock = SYSTEM,
) -> Page:
    """A page `asked` called from `remote`, answered, and hands at it."""
    page, offer = await a_page(asked, bell)
    await page.peer.setRemoteDescription(await answered(phone, offer, remote, clock))
    await patiently(
        lambda: page.opened.is_set() and phone._call is not None and phone._call.asked == asked,
        lambda: phone._call,
    )
    return page


@pytest.mark.outside
async def test_a_page_resuming_its_own_dropped_call_is_answered_and_takes_its_place(call: Call) -> None:
    """hands may not yet have noticed the call the page lost: the page's own stale call gives way to it."""
    page = await connected(call.phone, Asked(FIRST.page, "resume"), call.bell)
    [stale] = calls(call.recorded)
    assert (stale.facts["asked"], left(stale).reason) == (FIRST, "replaced")
    assert call.floor_control.gate.place == "phone"
    await page.peer.close()


@pytest.mark.outside
async def test_a_page_resuming_while_another_page_has_the_call_is_declined_and_moves_nothing(call: Call) -> None:
    other = Asked("another page", "resume")
    _, offer = await a_page(other, Doorbell())
    began = begun(SYSTEM)
    assert await call.phone.answer(offer, "192.168.7.31", began) == CallDeclined()
    [declined] = calls(call.recorded)
    assert (declined.outcome, dict(declined.facts)) == (
        "ok",
        {"remote": "192.168.7.31", "asked": other, "client": other.on_call(began), "ended": CallDeclined()},
    )
    # The page that had the call still has it, and still speaks for it.
    assert call.floor_control.gate.place == "phone"
    call.page.send("press")
    await call.until(lambda: call.floor_control.gate.state == "down")


async def test_a_page_resuming_while_another_page_has_an_offer_in_is_declined() -> None:
    """The user just pressed Connect on the other page: a page calling again on its own never takes that from them."""
    floor_control, recorded = FloorControl(SYSTEM, lambda _: None), list[Entry]()
    phone = Phone(
        SYSTEM,
        floor_control,
        audio_in_sample_rate=16000,
        audio_out_sample_rate=24000,
        record=recorded.append,
        speaking=lambda: False,
    )
    pressed, offer = await a_page(FIRST, Doorbell())
    await phone.answer(offer, "192.168.7.32", begun(SYSTEM))
    _, resumed = await a_page(Asked("another page", "resume"), Doorbell())
    assert await phone.answer(resumed, "192.168.7.33", begun(SYSTEM)) == CallDeclined()
    offered = phone._offered
    assert offered is not None
    assert offered.asked == FIRST
    await phone.stop()
    await pressed.peer.close()


async def test_a_resume_answered_alongside_a_press_never_takes_the_phone_from_it() -> None:
    """A press put in while a resume is still being answered is the page in the user's hand, whichever finishes first."""
    floor_control, recorded = FloorControl(SYSTEM, lambda _: None), list[Entry]()
    phone = Phone(
        SYSTEM,
        floor_control,
        audio_in_sample_rate=16000,
        audio_out_sample_rate=24000,
        record=recorded.append,
        speaking=lambda: False,
    )
    resumed, resume = await a_page(Asked("another page", "resume"), Doorbell())
    pressed, take = await a_page(FIRST, Doorbell())
    # The resume finishes answering after the press is put in.
    _, declined = await asyncio.gather(
        phone.answer(take, "192.168.7.35", begun(SYSTEM)), phone.answer(resume, "192.168.7.34", begun(SYSTEM))
    )
    assert declined == CallDeclined()
    offered = phone._offered
    assert offered is not None
    assert offered.asked == FIRST
    await phone.stop()
    await resumed.peer.close()
    await pressed.peer.close()


@pytest.mark.outside
async def test_a_page_resuming_with_no_call_up_is_answered() -> None:
    floor_control, recorded = FloorControl(SYSTEM, lambda _: None), list[Entry]()
    phone = Phone(
        SYSTEM,
        floor_control,
        audio_in_sample_rate=16000,
        audio_out_sample_rate=24000,
        record=recorded.append,
        speaking=lambda: False,
    )
    asked = Asked("a page hands restarted under", "resume")
    page = await connected(phone, asked, Doorbell())
    await phone.stop()
    [event] = calls(recorded)
    assert (event.facts["asked"], left(event).reason) == (asked, "stopped")
    await page.peer.close()


@pytest.mark.outside
async def test_a_page_taking_the_phone_takes_it_from_another_page(call: Call) -> None:
    page = await connected(call.phone, Asked("another page", "take"), call.bell)
    [replaced] = calls(call.recorded)
    assert (replaced.facts["asked"], left(replaced).reason) == (FIRST, "replaced")
    await page.peer.close()


@pytest.mark.outside
async def test_a_message_that_is_neither_audio_nor_the_button_is_said_and_moves_nothing(call: Call) -> None:
    errors: list[str] = []
    sink = logger.add(call.bell.after(lambda message: errors.append(str(message))), level="ERROR")
    try:
        call.page.send("wave")
        await call.until(lambda: bool(errors))
    finally:
        logger.remove(sink)
    assert "'wave'" in errors[0]
    assert call.floor_control.gate.state == "up"


# What a page that is never silent sends around one press: its first messages are held back (960 samples is 20 ms at 48 kHz,
# 1024 what a page cuts there), then a turn, then held back again.
HELD_BACK = [960, 1024, 1024]


def around_a_press(held: Callable[[int], bytes | str]) -> list[bytes | str]:
    """What such a page sends around one press, each message it held back as `held` writes a count of samples."""
    return [*map(held, HELD_BACK), "press", LOUD, LOUD, "release", *map(held, HELD_BACK)]


def zero_audio(samples: int) -> bytes:
    """The audio a count of `samples` stands for: that many samples of silence, 16-bit."""
    return bytes(2 * samples)


def heard(received: Sequence[GateWritten | GatedAudio]) -> list[tuple[str, int, int, int, bytes]]:
    """Each frame the pipeline received, with the gate as it was."""
    return [
        (gate.state, gate.ended.count("sent"), gate.turn, frame.sample_rate, frame.audio)
        for gate, frame in captured_under(received)
    ]


def closing_press(script: Sequence[bytes | str]) -> Callable[[Gate], bool]:
    """Whether a gate write is the end of `script` sent with a press after it: the turn that press opens, numbered by the
    turns the script ended."""
    return lambda gate: gate.turn_open and gate.turn == script.count("press")


async def heard_from(script: Sequence[bytes | str]) -> list[tuple[str, int, int, int, bytes]]:
    """What the pipeline hears of `script` sent by a page on a call of its own."""
    async with calling() as up:
        for said in [*script, "press"]:
            up.page.send(said)
        return heard(await up.through(closing_press(script)))


@pytest.mark.outside
async def test_a_script_is_heard_whole_when_its_frames_reach_the_pipeline_after_the_phone_has_taken_every_move() -> (
    None
):
    script = around_a_press(zero_audio)
    late = asyncio.Event()
    async with calling(handed_on=late.wait) as up:
        for said in [*script, "press"]:
            up.page.send(said)
        # The phone has taken every move of the script and its end, and the pipeline has been handed none of it.
        await up.until(lambda: up.phone.moves.qsize() == script.count("press") + script.count("release") + 1)
        assert up.received.empty()
        late.set()
        late_heard = heard(await up.through(closing_press(script)))
    assert late_heard == await heard_from(script)


@pytest.mark.outside
async def test_a_silence_is_heard_as_the_zero_audio_it_counts_and_a_turn_around_it_is_heard_as_ever() -> None:
    held = await heard_from(around_a_press(silence_message))
    zeros = await heard_from(around_a_press(zero_audio))
    assert held == zeros
    states = [state for state, *_ in held]
    # Silence before the turn, the turn's own audio, and silence after it that closes it.
    assert states[0] == "up"
    assert "down" in states
    assert states[-1] == "up"
    assert {rate for _, _, _, rate, _ in held} == {16000}
    assert all(any(audio) for state, _, _, _, audio in held if state == "down")
    assert all(not any(audio) for state, _, _, _, audio in held if state == "up")
    assert [sent for _, sent, _, _, _ in held][-1] == 1


@pytest.mark.outside
async def test_a_call_with_no_messages_stays_at_the_phone_until_the_channel_closes() -> None:
    clock = VirtualClock()
    async with calling(clock) as up:
        clock.advance(60)
        await settled()
        assert up.floor_control.gate.place == "phone"
        assert calls(up.recorded) == []

        up.page.channel.close()
        await up.until(lambda: bool(calls(up.recorded)))
        [recorded] = calls(up.recorded)
        assert up.floor_control.gate.place == "desk"
        assert left(recorded).reason == "hung up"
        assert left(recorded).transport == "channel closed"
        assert left(recorded).last_message_after_ms is None


# What one message of the page's may hold, or count in a `silence`, at a call's rate: 100 ms.
LARGEST_MESSAGE = [(48000, 4800), (44100, 4410), (16000, 1600)]
UNREADABLE_SILENCES = [
    json.dumps({"kind": "silence", "samples": samples})
    for samples in (0, -1, 1.5, 1024.0, "1024", True, None, [1024], 4801, 144000)
] + [
    '{"kind": "silence"}',
    '{"kind": "loud", "samples": 1024}',
    '{"samples": 1024}',
    "[1024]",
    "1024",
    "silence",
    "{",
    f'{{"kind": "silence", "samples": {"9" * 5000}}}',
    "[" * 100000,
]
UNREADABLE_AUDIO = [b"", b"\x01", b"\x01\x02\x03", bytes(2 * 4801)]


@pytest.mark.parametrize("said", [*UNREADABLE_SILENCES, *UNREADABLE_AUDIO, 7, None])
def test_what_the_page_sends_that_is_not_audio_a_silence_or_the_button_is_not_read(said: object) -> None:
    with pytest.raises(Rejected):
        parse_said(said, 48000)


@pytest.mark.parametrize(("rate", "most"), LARGEST_MESSAGE)
def test_audio_and_a_silence_are_read_from_one_sample_up_to_what_one_message_may_hold(rate: int, most: int) -> None:
    for samples in (1, most):
        assert parse_said(silence_message(samples), rate) == Silence(samples)
        assert parse_said(bytes(2 * samples), rate) == bytes(2 * samples)
    with pytest.raises(Rejected):
        parse_said(silence_message(most + 1), rate)
    with pytest.raises(Rejected):
        parse_said(bytes(2 * (most + 1)), rate)


@pytest.mark.parametrize("samples", [0, -1])
def test_a_silence_that_counts_no_samples_is_not_made(samples: int) -> None:
    with pytest.raises(Rejected):
        Silence(samples)


def test_audio_is_read_whole_and_the_button_as_the_moves_it_makes() -> None:
    assert parse_said(LOUD, 48000) == LOUD
    assert (parse_said("press", 48000), parse_said("release", 48000)) == ("start", "stop")


@pytest.mark.outside
@pytest.mark.parametrize("said", ["wave", silence_message(4801), silence_message(0), b"\x01\x02\x03"])
async def test_what_hands_cannot_read_is_said_makes_no_silence_and_is_counted_on_the_call(
    call: Call, said: bytes | str
) -> None:
    errors: list[str] = []
    sink = logger.add(call.bell.after(lambda message: errors.append(str(message))), level="ERROR")
    try:
        call.page.send(said)
        await call.until(lambda: bool(errors))
    finally:
        logger.remove(sink)
    call.page.send("press")
    assert captured_under(await call.through(lambda gate: gate.turn_open)) == []
    assert call.floor_control.gate.place == "phone"
    await call.phone.stop()
    [event] = calls(call.recorded)
    assert (left(event).rejected, left(event).held_back) == (1, 0)


@pytest.mark.outside
async def test_a_rejected_message_is_counted_and_stamped_without_ending_the_call() -> None:
    clock = VirtualClock()
    async with calling(clock) as up:
        errors: list[str] = []
        sink = logger.add(up.bell.after(lambda message: errors.append(str(message))), level="ERROR")
        try:
            clock.advance(2)
            up.page.send(silence_message(0))
            await up.until(lambda: bool(errors))
        finally:
            logger.remove(sink)
        clock.advance(60)
        await settled()
        assert up.floor_control.gate.place == "phone"
        up.page.channel.close()
        await up.until(lambda: bool(calls(up.recorded)))
        [recorded] = calls(up.recorded)
        assert left(recorded).rejected == 1
        assert left(recorded).last_message_after_ms == 2000


@pytest.mark.outside
async def test_the_call_says_how_many_samples_its_page_held_back() -> None:
    async with calling() as up:
        for samples in HELD_BACK:
            up.page.send(silence_message(samples))
        await up.until(lambda: up.phone._call is not None and up.phone._call.held_back == sum(HELD_BACK))
        await up.phone.stop()
        assert left(calls(up.recorded)[0]).held_back == sum(HELD_BACK)


@pytest.mark.outside
async def test_a_silence_hands_cannot_read_leaves_what_is_heard_as_if_it_had_not_been_sent() -> None:
    readable = [*map(silence_message, HELD_BACK)]
    assert await heard_from([silence_message(4801), *readable]) == await heard_from(readable)


def an_offer(rate: object) -> dict[str, object]:
    return {"sdp": "v=0", "type": "offer", "rate": rate, "page": "a page", "claim": "take"}


@pytest.mark.parametrize("rate", [3000, 44100, 48000, 768000])
def test_an_offer_is_read_at_the_rates_a_browsers_microphone_runs_at(rate: int) -> None:
    assert phonepage.parse_offer(an_offer(rate)).rate == rate


@pytest.mark.parametrize("rate", [True, 0, -48000, 2999, 768001, 1_000_000_000, 48000.0, "48000", None])
def test_an_offer_at_any_other_rate_is_not_read(rate: object) -> None:
    with pytest.raises(Rejected):
        phonepage.parse_offer(an_offer(rate))


Served = tuple[TestClient[web.Request, web.Application], Phone, FloorControl, list[Entry]]


def offered(offer: Offer) -> str:
    """`offer` as the page posts it."""
    return json.dumps(
        {"sdp": offer.sdp, "type": "offer", "rate": offer.rate, "page": offer.asked.page, "claim": offer.asked.claim}
    )


@pytest.fixture
async def page_server(tmp_path: Path) -> AsyncGenerator[Served, None]:
    floor_control, recorded, home = FloorControl(SYSTEM, lambda _: None), list[Entry](), Home(tmp_path)
    phone = Phone(
        SYSTEM,
        floor_control,
        audio_in_sample_rate=16000,
        audio_out_sample_rate=24000,
        record=recorded.append,
        speaking=lambda: False,
    )
    client = TestClient(
        TestServer(
            phone_pages(
                SYSTEM,
                HostRegistry(),
                FakeChildren(SYSTEM),
                phone,
                IdleBrain(),
                nobody_types,
                SummaryStore(Summaries(home.summaries)),
                home.audit,
                TOKEN,
                recorded.append,
                {},
                unused_gallery(),
                *unused_wake(home),
                read_detail=no_session_detail,
            )
        )
    )
    await client.start_server()
    yield client, phone, floor_control, recorded
    await phone.stop()
    await client.close()


@pytest.mark.outside
async def test_the_app_is_served_to_anyone_at_every_path_of_its_views_and_never_kept(page_server: Served) -> None:
    client, _, _, _ = page_server
    app = app_page()
    for path in APP_PATHS:
        shown = await client.get(path)
        assert (shown.status, shown.content_type, shown.headers["Cache-Control"], await shown.text()) == (
            200,
            "text/html",
            "no-store",
            app,
        )


class _Links(HTMLParser):
    """The links of a document: each one's attributes, and the text it says."""

    def __init__(self) -> None:
        super().__init__()
        self.links: list[tuple[dict[str, str | None], str]] = []
        self._inside = False

    @override
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            self.links.append((dict(attrs), ""))
            self._inside = True

    @override
    def handle_endtag(self, tag: str) -> None:
        if tag == "a":
            self._inside = False

    @override
    def handle_data(self, data: str) -> None:
        if self._inside:
            attrs, said = self.links[-1]
            self.links[-1] = (attrs, said + data)


def test_the_row_of_views_is_drawn_as_the_row_says_and_the_pages_not_in_the_app_open_in_a_tab() -> None:
    parsed = _Links()
    parsed.feed(app_page())
    assert [said for _, said in parsed.links] == [entry.label for entry in ROW]
    for (attrs, _), entry in zip(parsed.links, ROW, strict=True):
        assert attrs["href"] == entry.path
        # A view of the app is mounted by the router, and any other page is opened in a tab of its own.
        assert (attrs.get("data-view"), attrs.get("target")) == (
            (entry.view, None) if isinstance(entry, InApp) else (None, "_blank")
        )
    assert [name for name in APP_SCRIPTS if name.startswith("views/")] == [
        f"views/{entry.view}.js" for entry in ROW if isinstance(entry, InApp)
    ]


@pytest.mark.outside
async def test_every_script_the_app_is_made_of_is_served_to_anyone_and_never_kept(page_server: Served) -> None:
    client, _, _, _ = page_server
    for name in APP_SCRIPTS:
        served = await client.get(f"/{name}")
        assert (served.status, served.content_type, served.headers["Cache-Control"]) == (
            200,
            "text/javascript",
            "no-store",
        )


@pytest.mark.outside
async def test_the_script_the_pages_ask_hands_through_is_served_to_anyone_and_never_kept(page_server: Served) -> None:
    client, _, _, _ = page_server
    served = await client.get("/hands.js")
    assert (served.status, served.content_type, served.headers["Cache-Control"]) == (200, "text/javascript", "no-store")


@pytest.mark.outside
async def test_an_offer_without_the_phone_token_is_refused_and_recorded(page_server: Served) -> None:
    client, phone, floor_control, recorded = page_server
    page, offer = await a_page(FIRST, Doorbell())
    body = offered(offer)
    refused = await client.post("/offer", data=body, headers={"Authorization": "Bearer guessed"})
    # The refusal every route that takes the phone's token gives, and why, as each of them records it.
    assert (refused.status, await refused.text()) == (401, NO_TOKEN)
    [event] = calls(recorded)
    assert (event.outcome, event.error, event.parent_id) == ("failed", REFUSED, None)
    assert dict(event.facts) == {"remote": "127.0.0.1", "ended": CallRefused(REFUSED)}
    # Nothing from the phone moved the gate or was received: with no call, hands is at the desk, and the gate as it began.
    assert phone.moves.empty()
    assert floor_control.gate == Gate()
    taken = await client.post("/offer", data=body, headers={"Authorization": f"Bearer {TOKEN}"})
    assert taken.status == 200
    await page.peer.setRemoteDescription(await session_description(taken))
    await patiently(lambda: floor_control.gate.place == "phone", lambda: floor_control.gate.place)
    page.channel.close()
    await patiently(lambda: floor_control.gate.place == "desk", lambda: floor_control.gate.place)
    [_, up] = calls(recorded)
    assert (up.facts["remote"], left(up).reason) == ("127.0.0.1", "hung up")
    await page.peer.close()


@pytest.mark.outside
async def test_an_offer_that_is_no_offer_is_refused_and_is_one_event_saying_why(page_server: Served) -> None:
    client, _, _, recorded = page_server
    refused = await client.post("/offer", data="{}", headers={"Authorization": f"Bearer {TOKEN}"})
    assert refused.status == 400
    [event] = calls(recorded)
    assert (event.outcome, event.error, event.facts["ended"]) == (
        "failed",
        await refused.text(),
        CallRefused(await refused.text()),
    )


@pytest.mark.outside
@pytest.mark.parametrize(
    "body",
    [
        {"sdp": "v=0", "type": "offer", "rate": PAGE_RATE},
        {"sdp": "v=0", "type": "offer", "rate": PAGE_RATE, "page": "", "claim": "take"},
        {"sdp": "v=0", "type": "offer", "rate": PAGE_RATE, "page": "a page", "claim": "steal"},
    ],
    ids=["no page or claim", "a page with no name", "a claim that is neither"],
)
async def test_an_offer_that_does_not_say_which_page_asks_what_is_refused(
    page_server: Served, body: dict[str, object]
) -> None:
    client, _, _, recorded = page_server
    refused = await client.post("/offer", data=json.dumps(body), headers={"Authorization": f"Bearer {TOKEN}"})
    assert refused.status == 400
    [event] = calls(recorded)
    assert event.facts["ended"] == CallRefused(await refused.text())


@pytest.mark.outside
async def test_a_resume_the_page_server_declines_is_a_conflict_the_page_can_tell_apart(page_server: Served) -> None:
    client, _, floor_control, recorded = page_server
    taker, offer = await a_page(FIRST, Doorbell())
    taken = await client.post("/offer", data=offered(offer), headers={"Authorization": f"Bearer {TOKEN}"})
    await taker.peer.setRemoteDescription(await session_description(taken))
    await patiently(lambda: floor_control.gate.place == "phone", lambda: floor_control.gate.place)
    _, resumed = await a_page(Asked("another page", "resume"), Doorbell())
    declined = await client.post("/offer", data=offered(resumed), headers={"Authorization": f"Bearer {TOKEN}"})
    assert declined.status == 409
    assert calls(recorded)[-1].facts["ended"] == CallDeclined()
    await taker.peer.close()


@pytest.mark.outside
async def test_an_offer_whose_body_cannot_be_read_is_one_failed_event_saying_what_raised(page_server: Served) -> None:
    client, _, _, recorded = page_server
    unread = await client.post(
        "/offer",
        data=b"\xff\xfe",
        headers={"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json; charset=utf-8"},
    )
    assert unread.status == 500
    [event] = calls(recorded)
    assert (event.outcome, dict(event.facts)) == ("failed", {"remote": "127.0.0.1"})
    assert event.error is not None
    assert event.error.startswith("UnicodeDecodeError")
    assert event.stacktrace


async def test_an_offer_hands_cannot_answer_is_one_failed_event_and_raises() -> None:
    recorded: list[Entry] = []
    phone = Phone(
        SYSTEM,
        FloorControl(SYSTEM, lambda _: None),
        audio_in_sample_rate=16000,
        audio_out_sample_rate=24000,
        record=recorded.append,
        speaking=lambda: False,
    )
    with pytest.raises(ValueError, match="None is not in list"):
        await phone.answer(Offer("not a session description", "offer", PAGE_RATE, FIRST), "192.168.7.23", begun(SYSTEM))
    [event] = calls(recorded)
    assert (event.outcome, dict(event.facts)) == (
        "failed",
        {
            "remote": "192.168.7.23",
            "asked": FIRST,
            "client": ClientCall(FIRST.page, f"00-{event.trace_id}-{event.span_id}-01"),
        },
    )
    assert event.error is not None
    assert event.error.startswith("ValueError")
    assert event.stacktrace


class Desk:
    """The desk's speaker stream, kept: what was written to it."""

    def __init__(self) -> None:
        self.written: list[bytes] = []

    def write(
        self, audio: bytes, _synthesis: Synthesis | None, played: Callable[[float], None] | None = None,
        current: Callable[[], bool] = lambda: True,
    ) -> None:
        if not current():
            return
        self.written.append(audio)
        if played is not None:
            played(0.0)

    def cut(self, _writing: Synthesis | None, /, *, cues: bool = False) -> bool:
        _ = cues
        return False

    def end(self, end: Ended) -> None:
        pass

    def get_output_latency(self) -> float:
        return 0.0

    def counts(self) -> dict[str, int]:
        return {"pulled": 0, "underrun": 0}

    def start_stream(self) -> None: ...
    def stop_stream(self) -> None: ...
    def close(self) -> None: ...


@pytest.fixture
async def a_transport(call: Call) -> AsyncGenerator[tuple[GatedAudioTransport, Desk], None]:
    """The gated transport on the call's gate and phone, its desk stream kept, and cleaned up as the test ends, which ends
    its stream's writer."""
    echo = EchoCanceller()
    transport = GatedAudioTransport(
        SYSTEM,
        LocalAudioTransportParams(audio_in_enabled=True, audio_out_enabled=True),
        call.floor_control,
        call.phone,
        lambda _: None,
        make_echo=lambda: echo,
    )
    desk = Desk()
    transport.output().attach(cast(PortAudio, SimpleNamespace()), Output(desk, "MacBook Pro Speakers", echo))
    microphone = transport.input()
    microphone.attach(cast(PortAudio, SimpleNamespace()), Input(desk, "microphone", echo))
    microphone._sample_rate = 16000  # as setup sets it
    microphone.get_event_loop = asyncio.get_running_loop
    yield transport, desk
    await transport.output().cleanup()


@pytest.mark.outside
async def test_while_hands_is_at_the_phone_the_desk_is_neither_heard_nor_played_to(
    call: Call, a_transport: tuple[GatedAudioTransport, Desk]
) -> None:
    transport, desk = a_transport
    echo = cast(Output, transport.output().opened).echo  # the canceller the desk streams were attached with
    call.floor_control.move("start", "push-to-talk")  # a turn opened at the desk takes hands there...
    assert call.floor_control.gate.place == "desk"
    call.page.send("press")  # ...and one opened at the phone takes it back
    await call.until(lambda: call.floor_control.gate.place == "phone")
    transport.input()._captured(echo, b"\x7f\x7f" * 320, -0.02)
    # The page sent no audio, so any frame received before its release ends its turn would be the desk's.
    call.page.send("release")
    assert captured_under(await call.through(lambda gate: len(gate.ended) == 2)) == []
    speech = (np.full(24000 // 25, 6000, dtype=np.int16)).tobytes()
    assert await transport.output().write_audio_frame(
        OutputAudioRawFrame(audio=speech, sample_rate=24000, num_channels=1)
    )
    assert desk.written == []
    await call.until(lambda: any(np.abs(frame.to_ndarray()).max() > 1000 for frame in call.page.played))




@pytest.mark.outside
@pytest.mark.parametrize("open_channel", [True, False], ids=["active", "before channel opens"])
async def test_pinned_consent_failure_ends_a_vanished_page(
    monkeypatch: pytest.MonkeyPatch, open_channel: bool,
) -> None:
    bell, recorded = Doorbell(), list[Entry]()
    floor = FloorControl(SYSTEM, bell.after(recorded.append))
    phone = Phone(SYSTEM, floor, 16000, 24000, bell.after(recorded.append), lambda: False)
    page, offer = await a_page(FIRST, bell)
    browser_ice = page.channel.transport.transport.transport.iceGatherer.getLocalParameters().usernameFragment
    nominated = asyncio.Event()
    vanished = asyncio.Event()
    expired = asyncio.Event()
    loop = asyncio.get_running_loop()
    server_connected: asyncio.Future[None] = loop.create_future()
    browser_connected: asyncio.Future[None] = loop.create_future()
    consent = cast(Callable[[ice.Connection], Awaitable[None]], vars(ice.Connection)["query_consent"])
    receive = cast(Callable[[ice.StunProtocol, bytes | str, tuple[object, ...]], None],
                   vars(ice.StunProtocol)["datagram_received"])
    flush = cast(Callable[[RTCSctpTransport], Awaitable[None]], vars(RTCSctpTransport)["_data_channel_flush"])

    async def probe(connection: ice.Connection) -> None:
        if connection.local_username == browser_ice:
            # The vanished page cannot close its own ICE or send a DTLS alert.
            await asyncio.Future[None]()
        nominated.set()
        await vanished.wait()
        await consent(connection)
        expired.set()

    def packet(protocol: ice.StunProtocol, data: bytes | str, address: tuple[object, ...]) -> None:
        if not vanished.is_set() or protocol.receiver.local_username != browser_ice:
            receive(protocol, data, address)

    async def flush_after_open(transport: RTCSctpTransport) -> None:
        if open_channel or transport is not page.channel.transport:
            await flush(transport)

    def observe_connected(peer: RTCPeerConnection, connected: asyncio.Future[None]) -> None:
        @peer.on("connectionstatechange")
        def changed() -> None:
            if peer.connectionState == "connected" and not connected.done():
                connected.set_result(None)

    def observed_peer(config: RTCConfiguration) -> RTCPeerConnection:
        peer = RTCPeerConnection(config)
        observe_connected(peer, server_connected)
        return peer

    observe_connected(page.peer, browser_connected)
    monkeypatch.setattr(phone_module, "RTCPeerConnection", observed_peer)
    watch_consent: Callable[[ice.Connection], Awaitable[None]] = probe
    monkeypatch.setattr(ice.Connection, "query_consent", watch_consent)
    monkeypatch.setattr(ice.StunProtocol, "datagram_received", packet)
    monkeypatch.setattr(ice, "CONSENT_INTERVAL", 0)
    monkeypatch.setattr(ice, "CONSENT_FAILURES", 1)
    monkeypatch.setattr(RTCSctpTransport, "_data_channel_flush", flush_after_open)

    try:
        await page.peer.setRemoteDescription(await answered(phone, offer, "vanishing"))
        await nominated.wait()
        await server_connected
        await browser_connected
        if open_channel:
            await bell.until(lambda: floor.gate.place == "phone")
        else:
            assert floor.gate.place == "desk"
        vanished.set()
        await expired.wait()
        await bell.until(lambda: bool(calls(recorded)))
        [event] = calls(recorded)
        assert event.outcome == "failed"
        assert floor.gate.place == "desk"
        outcome = event.facts["ended"]
        if open_channel:
            assert isinstance(outcome, CallLeft)
        else:
            assert isinstance(outcome, CallUnreached)
        assert outcome.reason == "failed"
        assert outcome.transport in ("ICE failed", "peer closed")
    finally:
        vanished.set()
        await phone.stop()
        await page.peer.close()


async def nobody_types(text: Typed) -> None:
    raise AssertionError(f"nothing is typed into a page nobody opens, but {text!r} was")


class IdleBrain:
    """A brain with no turn in flight, as the page reads and stops it, counting the looks taken of it."""

    def __init__(self) -> None:
        self.looks = 0

    def work(self) -> BrainWork:
        self.looks += 1
        return Idle()

    def stop(self, turn: str) -> StopOutcome:
        return NotWorking()


TAILNET = "hands.example.ts.net"


def _tailnet(pair: tuple[Path, Path]) -> Tailnet:
    """What Tailscale answers for TAILNET, having issued `pair`."""
    return Tailnet(TAILNET, server_context(*pair), not_after(pair[0].read_bytes()))


def _der(pair: tuple[Path, Path]) -> bytes:
    return ssl.PEM_cert_to_DER_cert(pair[0].read_text())


async def _shown(port: int, server_name: str | None) -> bytes:
    """The certificate a phone asking for `server_name` is shown by the page served on `port`, as DER."""
    client = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    client.check_hostname = False
    client.verify_mode = ssl.CERT_NONE
    _, writer = await asyncio.open_connection("127.0.0.1", port, ssl=client, server_hostname=server_name)
    shown = cast(ssl.SSLObject, writer.get_extra_info("ssl_object")).getpeercert(binary_form=True)
    writer.close()
    await writer.wait_closed()
    assert shown is not None
    return shown


async def _asked_at(clock: VirtualClock, due: float) -> None:
    """Once the page waits to ask Tailscale again at `due`."""
    await clock.sleeping(due)


async def _served(
    home: Home, answers: list[Tailnet | Untailed], waits: list[float], monkeypatch: pytest.MonkeyPatch
) -> tuple[list[Entry], dict[str | None, bytes]]:
    """What serving the page records, on a loopback port the system picks, while Tailscale answers `answers`: the first
    as the page comes up and one each renewal after it, each renewal `waits` seconds after the ask before it, the page
    served from inside a unit of work of its own; and the certificate then shown to a phone asking for TAILNET, and for
    no name."""
    clock = VirtualClock()
    asking = iter(answers)

    async def asked() -> Tailnet | Untailed:
        return next(asking)

    monkeypatch.setattr(phonepage, "PHONE_HOST", "127.0.0.1")
    monkeypatch.setattr(Home, "phone_port", 0)
    recorded: list[Entry] = []
    phone = Phone(
        SYSTEM,
        FloorControl(SYSTEM, lambda _: None),
        audio_in_sample_rate=16000,
        audio_out_sample_rate=24000,
        record=recorded.append,
        speaking=lambda: False,
    )
    pages = phone_pages(
        SYSTEM,
        HostRegistry(),
        FakeChildren(SYSTEM),
        phone,
        IdleBrain(),
        nobody_types,
        SummaryStore(Summaries(home.summaries)),
        home.audit,
        phone_token(SYSTEM, home),
        recorded.append,
        {},
        unused_gallery(),
        *unused_wake(home),
        read_detail=no_session_detail,
    )
    with unit("hands.start", recorded.append, begun(clock)):
        serving = asyncio.create_task(phonepage.serve_phone(clock, pages, home, asked, recorded.append))
    await patiently(lambda: bool(events(recorded, "phone.served")), lambda: len(recorded))
    # A wait after each answer: the last is the one the page is left waiting out.
    *renewals, left = itertools.accumulate(waits)
    for due in renewals:
        await _asked_at(clock, due)
        clock.advance_to(due)
    await _asked_at(clock, left)
    [served] = events(recorded, "phone.served")
    port = served.facts["port"]
    assert isinstance(port, int)
    shown = {name: await _shown(port, name) for name in (TAILNET, None)}
    serving.cancel()
    with pytest.raises(asyncio.CancelledError):
        await serving
    await phone.stop()
    renewed = events(recorded, "phone.tailnet")
    # Each renewal is the root of a trace of its own, whatever was open where the page was served.
    assert len(renewed) == len(answers)
    assert all(event.parent_id is None for event in renewed)
    assert len({event.trace_id for event in renewed}) == len(renewed)
    return recorded, shown


DAY = 24 * 60 * 60.0


@pytest.mark.outside
async def test_the_page_served_under_the_tailnet_name_is_one_event_naming_it_and_when_its_certificate_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = Home(tmp_path)
    issued = own_certificate(SYSTEM, Home(tmp_path / "issued"))
    recorded, shown = await _served(home, [_tailnet(issued)], [DAY], monkeypatch)
    [served] = events(recorded, "phone.served")
    [event] = events(recorded, "phone.tailnet")
    assert served.outcome == event.outcome == "ok"
    port = served.facts["port"]
    ends = x509.load_der_x509_certificate(shown[TAILNET]).not_valid_after_utc
    assert dict(event.facts) == {
        "tailnet": TAILNET,
        "tailnet_not_after": ends,
        "asked_again_in": datetime.timedelta(days=1),
    }
    assert isinstance(port, int)
    assert port > 0
    assert shown == {TAILNET: _der(issued), None: _der((home.phone / "own.crt", home.phone / "own.floor_control"))}


@pytest.mark.outside
async def test_each_renewal_of_the_tailnet_certificate_is_one_event_and_one_tailscale_refuses_keeps_the_chain_served(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, renewed = (own_certificate(SYSTEM, Home(tmp_path / name)) for name in ("first", "renewed"))
    recorded, shown = await _served(
        Home(tmp_path),
        [_tailnet(first), _tailnet(renewed), Untailed("tailscale cert failed (1): rate limited")],
        [DAY, DAY, DAY],
        monkeypatch,
    )
    _, ok, failed = events(recorded, "phone.tailnet")
    served = {
        "tailnet": TAILNET,
        "tailnet_not_after": x509.load_der_x509_certificate(shown[TAILNET]).not_valid_after_utc,
        "asked_again_in": datetime.timedelta(days=1),
    }
    assert (ok.outcome, dict(ok.facts)) == ("ok", served)
    # The refusal says why, and names the chain still served, and when it ends: it is asked again a day on, as ever.
    assert (failed.outcome, failed.error, dict(failed.facts)) == (
        "failed",
        "tailscale cert failed (1): rate limited",
        served,
    )
    assert shown[TAILNET] == _der(renewed)


@pytest.mark.outside
async def test_a_disconnected_tailnet_retires_its_name_until_it_reconnects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    issued = own_certificate(SYSTEM, Home(tmp_path / "issued"))
    recorded, shown = await _served(
        Home(tmp_path), [_tailnet(issued), Untailed("Stopped", disconnected=True)], [DAY, 60.0], monkeypatch,
    )
    _, stopped = events(recorded, "phone.tailnet")
    assert stopped.facts == {"asked_again_in": datetime.timedelta(minutes=1)}
    assert shown[TAILNET] == shown[None]


@pytest.mark.outside
async def test_a_page_tailscale_refused_at_the_start_is_served_under_the_tailnet_name_within_a_minute_of_it_giving_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    issued = own_certificate(SYSTEM, Home(tmp_path / "issued"))
    refused = "Tailscale is not connected to the tailnet: its state is Starting"
    recorded, shown = await _served(Home(tmp_path), [Untailed(refused), _tailnet(issued)], [60.0, DAY], monkeypatch)
    [served] = events(recorded, "phone.served")
    assert served.outcome == "ok"
    assert isinstance(served.facts["port"], int)
    failure, renewed = events(recorded, "phone.tailnet")
    assert (failure.outcome, failure.error, dict(failure.facts)) == (
        "failed", refused, {"asked_again_in": datetime.timedelta(minutes=1)},
    )
    assert (renewed.outcome, dict(renewed.facts)) == (
        "ok",
        {
            "tailnet": TAILNET,
            "tailnet_not_after": not_after(issued[0].read_bytes()),
            "asked_again_in": datetime.timedelta(days=1),
        },
    )
    assert shown[TAILNET] == _der(issued)


@pytest.mark.outside
async def test_a_tailscale_that_goes_on_refusing_is_asked_again_ever_less_often_down_to_once_a_day(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A machine whose Tailscale is never there: each ask fails its event, and the asks back off to the daily renewal.
    waits = [60.0, 120.0, 240.0, 480.0, 960.0, 1920.0, 3840.0, 7680.0, 15360.0, 30720.0, 61440.0, DAY, DAY]
    recorded, shown = await _served(
        Home(tmp_path), [Untailed("the tailscale command is not on the PATH")] * len(waits), waits, monkeypatch
    )
    asked = events(recorded, "phone.tailnet")
    assert [(event.outcome, event.error) for event in asked] == [
        ("failed", "the tailscale command is not on the PATH")
    ] * len(waits)
    assert [event.facts["asked_again_in"] for event in asked] == [datetime.timedelta(seconds=wait) for wait in waits]
    assert shown[TAILNET] == shown[None]


@pytest.mark.outside
async def test_a_call_to_the_served_page_is_the_root_of_a_trace_of_its_own_and_the_brain_conversation_and_backlog_are_served_beside_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The page's requests run in a context copied inside `phone.served`, which ended as the page came up.
    async def asked() -> Untailed:
        return Untailed("the tailscale command is not on the PATH")

    monkeypatch.setattr(phonepage, "PHONE_HOST", "127.0.0.1")
    monkeypatch.setattr(Home, "phone_port", 0)
    recorded: list[Entry] = []
    phone = Phone(
        SYSTEM,
        FloorControl(SYSTEM, lambda _: None),
        audio_in_sample_rate=16000,
        audio_out_sample_rate=24000,
        record=recorded.append,
        speaking=lambda: False,
    )
    typed: list[str] = []

    async def typing(submission: Typed) -> None:
        typed.append(submission.text)

    home = Home(tmp_path)
    token = phone_token(SYSTEM, home)
    serving = asyncio.create_task(
        phonepage.serve_phone(
            SYSTEM,
            phone_pages(
                SYSTEM,
                HostRegistry(),
                FakeChildren(SYSTEM),
                phone,
                IdleBrain(),
                typing,
                SummaryStore(Summaries(home.summaries)),
                home.audit,
                token,
                recorded.append,
                {},
                unused_gallery(),
                *unused_wake(home),
                read_detail=no_session_detail,
            ),
            home,
            asked,
            recorded.append,
        )
    )
    await patiently(lambda: len(recorded) > 0, lambda: len(recorded))
    [served] = events(recorded, "phone.served")
    unverified = ssl.create_default_context()
    unverified.check_hostname, unverified.verify_mode = False, ssl.CERT_NONE
    async with (
        ClientSession() as session,
        session.post(f"https://127.0.0.1:{served.facts['port']}/offer", data="{}", ssl=unverified) as refused,
    ):
        assert refused.status == 401
    # The gallery is mounted on the phone's server: its read is refused for want of the token, not unrouted.
    async with (
        ClientSession() as session,
        session.get(f"https://127.0.0.1:{served.facts['port']}/gallery/state", ssl=unverified) as gallery,
    ):
        assert gallery.status == 401
    [event] = calls(recorded)
    assert event.parent_id is None
    assert event.trace_id != served.trace_id
    authorized = {"Authorization": bearer(token)}
    async with (
        ClientSession() as session,
        session.post(
            f"https://127.0.0.1:{served.facts['port']}/conversation/typed",
            json={"text": "hello"},
            headers=authorized,
            ssl=unverified,
        ) as sent,
    ):
        assert sent.status == 202
    assert typed == ["hello"]
    async with (
        ClientSession() as session,
        session.get(
            f"https://127.0.0.1:{served.facts['port']}/backlog/tickets", headers=authorized, ssl=unverified
        ) as unnamed,
    ):
        assert unnamed.status == 400
        assert "project" in await unnamed.text()
    async with (
        ClientSession() as session,
        session.get(f"https://127.0.0.1:{served.facts['port']}/brain", headers=authorized, ssl=unverified) as read,
    ):
        assert read.status == 200
        assert (await read.json())["shown"] == {"doing": "idle", "calls": []}
    # Nothing on the page reaches a working session.
    async with (
        ClientSession() as session,
        session.post(
            f"https://127.0.0.1:{served.facts['port']}/sessions/s1/interrupt", headers=authorized, ssl=unverified
        ) as gone,
    ):
        assert gone.status == 404
    serving.cancel()
    with pytest.raises(asyncio.CancelledError):
        await serving
    await phone.stop()


@pytest.mark.outside
async def test_a_read_the_page_leaves_waiting_at_hands_ends_there_saying_the_page_left_and_no_long_poll_goes_on_for_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def asked() -> Untailed:
        return Untailed("the tailscale command is not on the PATH")

    monkeypatch.setattr(phonepage, "PHONE_HOST", "127.0.0.1")
    monkeypatch.setattr(Home, "phone_port", 0)
    recorded: list[Entry] = []
    phone = Phone(
        SYSTEM,
        FloorControl(SYSTEM, lambda _: None),
        audio_in_sample_rate=16000,
        audio_out_sample_rate=24000,
        record=recorded.append,
        speaking=lambda: False,
    )
    home = Home(tmp_path)
    token = phone_token(SYSTEM, home)
    brain = IdleBrain()
    serving = asyncio.create_task(
        phonepage.serve_phone(
            SYSTEM,
            phone_pages(
                SYSTEM,
                HostRegistry(),
                FakeChildren(SYSTEM),
                phone,
                brain,
                nobody_types,
                SummaryStore(Summaries(home.summaries)),
                home.audit,
                token,
                recorded.append,
                {},
                unused_gallery(),
                *unused_wake(home),
                read_detail=no_session_detail,
            ),
            home,
            asked,
            recorded.append,
        )
    )
    await patiently(lambda: events(recorded, "phone.served") != [], lambda: len(recorded))
    [served] = events(recorded, "phone.served")
    unverified = ssl.create_default_context()
    unverified.check_hostname, unverified.verify_mode = False, ssl.CERT_NONE
    authorized = {"Authorization": bearer(token)}
    address = f"https://127.0.0.1:{served.facts['port']}/brain"
    async with ClientSession() as session:
        async with session.get(address, headers=authorized, ssl=unverified) as first:
            seen = (await first.json())["seen"]

        async def second() -> None:
            async with session.get(f"{address}?seen={seen}", headers=authorized, ssl=unverified) as read:
                await read.read()

        # The second read waits at hands for the brain to change: it has looked twice, the first look and one more. The
        # page goes away while it waits.
        waiting = asyncio.create_task(second())
        await patiently(lambda: brain.looks >= 3, lambda: brain.looks)
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
    await patiently(lambda: len(events(recorded, "brain.read")) == 2, lambda: len(recorded))
    answered, left = events(recorded, "brain.read")
    # The wait ended with the page, long before the 25 s it would have run.
    waited = left.facts["waited_ms"]
    assert isinstance(waited, float)
    assert waited < 5_000
    assert (answered.facts["page_left"], left.facts["page_left"]) == (False, True)
    serving.cancel()
    with pytest.raises(asyncio.CancelledError):
        await serving
    await phone.stop()


@pytest.mark.outside
async def test_a_deed_whose_phone_goes_away_before_it_is_answered_runs_to_its_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def asked() -> Untailed:
        return Untailed("the tailscale command is not on the PATH")

    monkeypatch.setattr(phonepage, "PHONE_HOST", "127.0.0.1")
    monkeypatch.setattr(Home, "phone_port", 0)
    recorded: list[Entry] = []
    phone = Phone(
        SYSTEM,
        FloorControl(SYSTEM, lambda _: None),
        audio_in_sample_rate=16000,
        audio_out_sample_rate=24000,
        record=recorded.append,
        speaking=lambda: False,
    )
    typed: list[str] = []
    typing_begun, typing_may_end = asyncio.Event(), asyncio.Event()

    async def typing(submission: Typed) -> None:
        typing_begun.set()
        await typing_may_end.wait()
        typed.append(submission.text)

    home = Home(tmp_path)
    token = phone_token(SYSTEM, home)
    serving = asyncio.create_task(
        phonepage.serve_phone(
            SYSTEM,
            phone_pages(
                SYSTEM,
                HostRegistry(),
                FakeChildren(SYSTEM),
                phone,
                IdleBrain(),
                typing,
                SummaryStore(Summaries(home.summaries)),
                home.audit,
                token,
                recorded.append,
                {},
                unused_gallery(),
                *unused_wake(home),
                read_detail=no_session_detail,
            ),
            home,
            asked,
            recorded.append,
        )
    )
    await patiently(lambda: events(recorded, "phone.served") != [], lambda: len(recorded))
    [served] = events(recorded, "phone.served")
    unverified = ssl.create_default_context()
    unverified.check_hostname, unverified.verify_mode = False, ssl.CERT_NONE
    async with ClientSession() as session:

        async def sending() -> None:
            async with session.post(
                f"https://127.0.0.1:{served.facts['port']}/conversation/typed",
                json={"text": "hello"},
                headers={"Authorization": bearer(token)},
                ssl=unverified,
            ):
                pass

        # The phone goes away while hands is still typing what it sent, and hands finishes it.
        posting = asyncio.create_task(sending())
        await typing_begun.wait()
        posting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await posting
    typing_may_end.set()
    await patiently(lambda: events(recorded, "conversation.typed") != [], lambda: len(recorded))
    [event] = events(recorded, "conversation.typed")
    assert (typed, event.outcome) == (["hello"], "ok")
    serving.cancel()
    with pytest.raises(asyncio.CancelledError):
        await serving
    await phone.stop()


def test_the_phone_token_is_made_once_readable_by_the_user_alone(tmp_path: Path) -> None:
    home = Home(tmp_path)
    token = phone_token(SYSTEM, home)
    assert token
    assert phone_token(SYSTEM, home) == token
    assert (home.phone / "token").stat().st_mode & 0o777 == 0o600
    # Nothing is left beside it from its making.
    assert [path.name for path in home.phone.iterdir()] == ["token"]


def test_a_token_file_that_holds_no_token_lets_no_call_in(tmp_path: Path) -> None:
    home = Home(tmp_path)
    home.phone.mkdir(parents=True)
    (home.phone / "token").write_text("\n")
    with pytest.raises(Rejected, match="holds no token"):
        phone_token(SYSTEM, home)


def test_a_token_a_hands_from_before_kept_as_key_is_the_token_after_so_a_phone_paired_then_still_connects(
    tmp_path: Path,
) -> None:
    home = Home(tmp_path)
    home.phone.mkdir(parents=True)
    (home.phone / "key").write_text("paired before the upgrade\n")
    (home.phone / "key").chmod(0o600)
    assert phone_token(SYSTEM, home) == "paired before the upgrade"
    # Moved to its name once, readable by the user alone as it was, and read there from then on.
    assert [path.name for path in home.phone.iterdir()] == ["token"]
    assert (home.phone / "token").stat().st_mode & 0o777 == 0o600
    assert phone_token(SYSTEM, home) == "paired before the upgrade"


def test_hands_own_certificate_is_kept_until_near_its_end_and_made_again_then(tmp_path: Path) -> None:
    home = Home(tmp_path)
    made = datetime.datetime(2026, 10, 3, tzinfo=datetime.UTC)
    cert, key = own_certificate(VirtualClock(made), home)
    first = cert.read_bytes()
    assert own_certificate(VirtualClock(made + datetime.timedelta(days=300)), home) == (cert, key)
    assert cert.read_bytes() == first
    own_certificate(VirtualClock(made + datetime.timedelta(days=397 - RENEW_DAYS + 1)), home)
    assert cert.read_bytes() != first
    # The certificate and its key are a pair a server loads.
    server_context(cert, key)
    assert key.stat().st_mode & 0o777 == 0o600


async def test_two_buttons_ahead_of_their_microphone_marks_keep_their_own_offers() -> None:
    clock = VirtualClock()
    floor = FloorControl(clock, lambda _: None)
    phone = MemoryPhone(clock, floor, 16000, 24000, lambda _: None, lambda: False)
    call = await memory_call(phone, clock, "browser", lambda _: None, arms=True)
    opened: list[tuple[int, bool]] = []
    played = False

    def capture(destination: ClientCall) -> Callable[[int], None]:
        assert destination == call.asked.on_call(call.began)
        heard = played
        return lambda turn: opened.append((turn, heard))

    phone.on_physical_press(capture)
    try:
        phone.hear(call, "arm")
        played = True
        phone.hear(call, "arm")
        phone.hear(call, "start")
        phone.hear(call, "stop")
        phone.hear(call, "start")
        assert opened == [(0, False), (1, True)]
    finally:
        await phone.stop()


@pytest.mark.parametrize("recognizes", [False, True], ids=["hub recognition", "client recognition"])
async def test_a_phone_press_times_out_while_audio_keeps_its_call_alive(recognizes: bool) -> None:
    clock = VirtualClock()
    floor = FloorControl(clock, lambda _: None)
    phone = MemoryPhone(clock, floor, 16000, 24000, lambda _: None, lambda: False)
    messages: list[str] = []
    call = await memory_call(phone, clock, "phone", messages.append, recognizes=recognizes)
    destination = call.asked.on_call(call.began)

    def send(message: str | bytes) -> None:
        parsed = parse_said(message, call.rate)
        phone.hear(call, parsed)

    async def speaking_until(when: float) -> None:
        send(LOUD)
        clock.advance_to(when)
        await settled()

    try:
        first_deadline = clock.now() + MAX_SPEECH_SECONDS
        send("press")
        await speaking_until(2)
        send("release")
        send("press")
        turn, deadline = floor.gate.turn, clock.now() + MAX_SPEECH_SECONDS
        clip = Clip(2, "phone push-to-talk", destination, client_recognizes=recognizes)
        phone.tell(ClipOpened(clip, turn), clip.reply_to)

        # The first press's deadline passes while the second press is open.
        await speaking_until(first_deadline)
        assert (floor.gate.state, floor.gate.turn) == ("down", turn)
        await speaking_until(deadline)
        assert (floor.gate.place, floor.gate.state, floor.gate.ended) == ("phone", "up", ("sent", "sent"))
        assert [phone.moves.get_nowait() for _ in range(4)] == ["start", "stop", "start", "timeout"]
        phone.tell(ClipReleased(clip), destination)
        assert Payload.parse(messages[-1].encode()).fields == {
            "kind": "milestone",
            "milestone": "released",
            "clip": 2,
            "place": "phone",
        }

        # A phone that finishes its own press later can still return words for the same clip.
        send("release")
        if recognizes:
            send('{"kind":"words","press":2,"clip":2,"text":"the finished press"}')
            assert await phone.recognizer(Scripted([])).transcribed(clip, Sound(b"", b"", None)) == "the finished press"
        send("press")
        assert (floor.gate.place, floor.gate.state, floor.gate.ended) == ("phone", "down", ("sent", "sent"))
        taken = Clip(3, "phone push-to-talk", destination)
        phone.tell(ClipOpened(taken, floor.gate.turn), destination)
        _ = floor.move("start", "push-to-talk")
        phone.tell(ClipReleased(taken), destination)
        assert Payload.parse(messages[-1].encode()).fields == {
            "kind": "milestone",
            "milestone": "released",
            "clip": 3,
            "place": "desk",
        }
    finally:
        await phone.stop()


@pytest.mark.parametrize("interrupt", [True, False])
async def test_phone_audio_retires_on_a_cut_or_silent_speaker_without_blocking_the_next_reply(interrupt: bool) -> None:
    clock = VirtualClock()
    floor = FloorControl(clock, lambda _: None)
    phone = MemoryPhone(
        clock, floor, audio_in_sample_rate=16000, audio_out_sample_rate=24000, record=lambda _: None, speaking=lambda: False
    )
    messages = asyncio.Queue[str]()
    call = await memory_call(phone, clock, "browser", messages.put_nowait, drains=True)
    destination = call.asked.on_call(call.began)
    player: phone_module.ReadbackPlayer = phone
    try:
        first = asyncio.ensure_future(player.play_readback(destination, bytes(8000), 4000))
        _ = await messages.get()
        request = Payload.parse((await messages.get()).encode())
        assert request.text("kind") == "play"
        if interrupt:
            phone.stop_playback(destination)
        else:
            # A segment at this rate lasts a second and its receipt has three seconds to arrive.
            clock.advance(4.0)
        assert not await first
        retired = Payload.parse((await messages.get()).encode())
        assert retired.text("kind") == "retire"
        assert retired.text("utterance") == request.text("utterance")
        second = asyncio.ensure_future(player.play_readback(destination, bytes(400), 4000))
        _ = await messages.get()
        message = await messages.get()
        next_line = Payload.parse(message.encode())
        phone.hear(call, phone_module.ClientPlayed(next_line.text("utterance"), 0.05))
        assert await second
    finally:
        await phone.stop()


async def test_readback_refuses_a_whole_segment_until_the_same_call_can_send_it() -> None:
    clock = VirtualClock()
    floor = FloorControl(clock, lambda _: None)
    recorded: list[Entry] = []
    phone = MemoryPhone(clock, floor, 16000, 24000, recorded.append, lambda: False)
    sent: list[str] = []
    call = await memory_call(phone, clock, "browser", sent.append, drains=True)
    channel = cast(Mock, call.channel)
    destination = call.asked.on_call(call.began)
    player: phone_module.ReadbackPlayer = phone
    audio = b"\x12\x34" * 24000
    # The channel has room for a PCM message, but not the complete one-second segment.
    channel.bufferedAmount = 100_000
    attempts = [asyncio.ensure_future(player.play_readback(destination, audio, 24000))]
    try:
        await settled()
        assert sent == []
        assert attempts[0].done()
        assert not await attempts[0]
        assert phone.call_for(destination.call) == destination
        [failure] = events(recorded, "client.playback")
        assert failure.error == "the phone's readback channel is still sending previous audio"

        channel.bufferedAmount = 0
        delivered = asyncio.ensure_future(player.play_readback(destination, audio, 24000))
        attempts.append(delivered)
        await settled()
        *chunks, play = [Payload.parse(message.encode()) for message in sent]
        assert chunks
        assert all(chunk.text("kind") == "pcm" for chunk in chunks)
        assert b"".join(base64.b64decode(chunk.text("samples")) for chunk in chunks) == audio
        assert play.text("kind") == "play"
        assert play.integer("bytes") == len(audio)
        assert all(chunk.text("utterance") == play.text("utterance") for chunk in chunks)
        phone.hear(call, phone_module.ClientPlayed(play.text("utterance"), 1.0))
        assert await delivered
    finally:
        await phone.stop()
        _ = await asyncio.gather(*attempts)


async def test_only_a_wake_after_the_last_played_segment_can_take_its_confirmation() -> None:
    clock = VirtualClock()
    floor = FloorControl(clock, lambda _: None)
    phone = MemoryPhone(clock, floor, 16000, 24000, lambda _: None, lambda: False)
    call = await memory_call(phone, clock, "browser", lambda _: None, arms=True)
    captured: list[int] = []
    phone.on_physical_press(lambda _: captured.append)
    try:
        phone.hear(call, parse_said('{"kind":"mode","mode":"wake word"}', 16000))
        phone.hear(call, parse_said('{"kind":"wake","score":0.9,"overlapped":true}', 16000))
        assert floor.gate.turn_open
        assert not captured
        phone.hear(call, parse_said('{"kind":"mode","mode":"off"}', 16000))
        phone.hear(call, parse_said('{"kind":"mode","mode":"wake word"}', 16000))
        phone.hear(call, parse_said('{"kind":"wake","score":0.9,"overlapped":false}', 16000))
        assert captured == [1]
    finally:
        await phone.stop()
