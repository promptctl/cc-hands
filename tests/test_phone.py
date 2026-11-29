"""The phone's call, made by a page played here by aiortc over loopback: its microphone and button in, hands' speech out."""

import asyncio
import datetime
import itertools
import json
import ssl
from html.parser import HTMLParser
from collections.abc import AsyncGenerator, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from importlib import resources
from types import SimpleNamespace
from unittest.mock import Mock
from typing import cast, get_args

import numpy as np
import pytest
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestClient, TestServer
from loguru import logger
from cryptography import x509
from aiortc import MediaStreamTrack, RTCConfiguration, RTCDataChannel, RTCDataChannelParameters, RTCPeerConnection, RTCSessionDescription
from av import AudioFrame
from pipecat.frames.frames import OutputAudioRawFrame
from pipecat.transports.local.audio import LocalAudioTransportParams

from hands.virtualclock import VirtualClock
from hands.clock import SYSTEM, Clock
from hands.sessions.audit import Entry
from hands.voice.echo import EchoCanceller
from hands.voice.microphone import KeyedAudioTransport, Output, PortAudio
from hands.voice import phone as phone_module
from hands.voice.clips import Clip
from hands.voice.clipowner import ClipOwner
from hands.voice.latency import LatencyObserver
from hands.voice.milestone import UNHEARD, ClipDiscarded, ClipOpened, ClipReleased, Milestone, Told, TurnUnopened
from hands.voice.phone import Asked, CallDeclined, CallLeft, CallRefused, CallUnreached, Offer, Opened, Phone, Quiet, Unopened, UnopenedReason, answer, kind, parse_said, quiet_message, release_message
from hands.voice.transcript import BargeIn, Heard, Line, Saying, Spoken
from hands.sessions.home import Home
from hands.sessions.payload import Rejected
from hands.core.brainwork import BrainWork, Idle, NotWorking, StopOutcome
from hands.sessions.summaries import Summaries
from hands.sessions.wide import WideEvent, begun, unit
from hands.core.bearer import bearer
from hands.voice import phonepage
from hands.voice.phoneaddress import RENEW_DAYS, Tailnet, Untailed, not_after, own_certificate, phone_key, server_context
from hands.voice.phonepage import APP_PATHS, APP_SCRIPTS, ROW, InApp, app_page, phone_pages
from hands.voice.trigger import PHONE_WAKE
from hands.voice.ptt import Framed, Gate, GateWritten, KeyedAudio, Open, PushToTalk
from hands.voice.summaries import SummaryStore
from hands.voice.gallerypage import Gallery
from hands.voice.pinnedfile import Release
from hands.voice.wakemodels import WakeModels
from hands.voice.wakeword import Pretrained
from hands.voice.synthesis import Ended, Synthesis
from conftest import captured_under, consuming, events, patiently, running, taken
from fakechildren import FakeChildren
from fakedtln import passing
from test_clipowner import Scripted


def unused_gallery() -> Gallery:
    """A gallery no request in these tests reads: the page's own routes are tested in test_gallerypage, and the one check
    that the phone's server mounts them is made on the port below."""
    return Gallery(voices=Mock(), levels=Mock(), desk=Mock(), own=Mock(), switches=Mock(), wake=Pretrained())


def unused_wake(home: Home) -> tuple[WakeModels, Release]:
    """The wake word's models and runtime no request in these tests reads: the routes that serve them are tested in test_phonewake."""
    return WakeModels(home.wake_word, SYSTEM), Release(home.onnx_runtime, SYSTEM)


KEY = "the-phone-key"
PAGE_RATE = 48000
# Twenty milliseconds of the page's microphone, as one message: loud, then the same length of silence.
LOUD = (np.full(PAGE_RATE // 50, 8000, dtype=np.int16)).tobytes()


def wake_message(score: object = 0.93) -> str:
    return json.dumps({"kind": "wake", "score": score})


def level_message(level: str) -> str:
    return json.dumps({"kind": "level", "level": level})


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


async def a_page(asked: Asked = FIRST) -> tuple[Page, Offer]:
    peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
    peer.addTransceiver("audio", direction="recvonly")
    channel = peer.createDataChannel("talk", ordered=True)
    page = Page(peer, channel, [], [], asyncio.Event())
    channel.on("open", page.opened.set)
    channel.on("message", page.told.append)

    @peer.on("track")
    def heard(track: MediaStreamTrack) -> None:  # pyright: ignore[reportUnusedFunction]
        async def listen() -> None:
            while True:
                page.played.append(await track.recv())  # pyright: ignore[reportUnknownMemberType, reportArgumentType]

        asyncio.ensure_future(listen())

    await peer.setLocalDescription(await peer.createOffer())
    return page, Offer(peer.localDescription.sdp, "offer", PAGE_RATE, asked)


async def answered(phone: Phone, offer: Offer, remote: str) -> RTCSessionDescription:
    """hands' answer to an offer it takes."""
    match await phone.answer(offer, remote, begun(SYSTEM)):
        case RTCSessionDescription() as answer:
            return answer
        case declined:
            pytest.fail(f"hands declined the offer: {declined}")


def calls(recorded: list[Entry]) -> list[WideEvent]:
    """Each call's one event, as each ended."""
    return [entry for entry in recorded if isinstance(entry, WideEvent) and entry.event == "phone.call"]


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
    key: PushToTalk
    page: Page
    recorded: list[Entry]
    # The pipeline's input, from the gate's first write on: each write and each frame, in order.
    received: asyncio.Queue[GateWritten | KeyedAudio]

    async def until(self, done: Callable[[], bool]) -> None:
        async with asyncio.timeout(5):
            while not done():
                await asyncio.sleep(0.01)

    def drain(self) -> list[GateWritten | KeyedAudio]:
        """What the pipeline has received and the test has not yet drained."""
        drained: list[GateWritten | KeyedAudio] = []
        while not self.received.empty():
            drained.append(self.received.get_nowait())
        return drained


def a_phone(clock: Clock = SYSTEM) -> tuple[Phone, PushToTalk, list[Entry]]:
    """hands' phone, its watch on `clock`, the gate it moves, and the one record both write, as the daemon runs them."""
    recorded = list[Entry]()
    key = PushToTalk(SYSTEM, recorded.append)
    return Phone(clock, key, heard_rate=16000, played_rate=24000, record=recorded.append, speaking=lambda: False), key, recorded


@asynccontextmanager
async def calling(clock: Clock = SYSTEM) -> AsyncGenerator[Call, None]:
    """A call up, hands at the phone, ended as the block ends, its watch on `clock`."""
    phone, key, recorded = a_phone(clock)
    received: asyncio.Queue[GateWritten | KeyedAudio] = asyncio.Queue()
    async with consuming(key, received.put):
        page = await connected(phone, FIRST, "192.168.7.20")
        try:
            yield Call(phone, key, page, recorded, received)
        finally:
            await page.peer.close()
            await phone.stop()


@pytest.fixture
async def call() -> AsyncGenerator[Call, None]:
    async with calling() as up:
        yield up


@pytest.mark.outside
async def test_a_call_puts_hands_at_the_phone(call: Call) -> None:
    assert call.key.gate.place == "phone"
    # A call's one event is written as it ends.
    assert calls(call.recorded) == []



@pytest.mark.outside
async def test_the_moves_a_call_makes_are_part_of_its_trace() -> None:
    phone, key, recorded = a_phone()
    page, offer = await a_page()
    await page.peer.setRemoteDescription(await answered(phone, offer, "192.168.7.20"))
    async with asyncio.timeout(10):
        while key.gate.place != "phone":
            await asyncio.sleep(0.01)
    phone.hang_up("hung up")
    [made] = calls(recorded)
    moves = [(move.facts["after"], move.trace_id, move.parent_id) for move in events(recorded, "place.moved")]
    assert moves == [("phone", made.trace_id, made.span_id), ("desk", made.trace_id, made.span_id)]
    await page.peer.close()
    await phone.stop()

@pytest.mark.outside
async def test_a_turn_holds_what_was_said_while_the_button_was_down_and_nothing_else(call: Call) -> None:
    for said in [LOUD, "press", LOUD, LOUD, release_message(1, "button"), LOUD]:
        call.page.send(said)
    await call.until(lambda: call.phone.moves.qsize() == 2 and call.received.qsize() >= 4)
    await asyncio.sleep(0.1)
    frames = captured_under(call.drain())
    # Each message is resampled to the pipeline's rate and delivered behind the button's write as it stood when the
    # message arrived: the order of the pipeline's input is the order the page sent it in.
    keyed = [(gate.key, any(frame.audio)) for gate, frame in frames]
    down = [loud for key, loud in keyed if key == "down"]
    assert down and all(down)
    assert all(not loud for key, loud in keyed if key == "up")
    first_down, last_down = [key for key, _ in keyed].index("down"), len(keyed) - 1 - [key for key, _ in keyed][::-1].index("down")
    assert all(key == "up" for key, _ in keyed[:first_down]) and all(key == "up" for key, _ in keyed[last_down + 1 :])
    assert all(frame.sample_rate == 16000 for _, frame in frames)
    assert [call.phone.moves.get_nowait(), call.phone.moves.get_nowait()] == ["start", "stop"]
    assert call.key.gate.key == "up"


@pytest.mark.outside
async def test_the_desk_cannot_end_a_turn_held_at_the_phone(call: Call) -> None:
    call.page.send("press")
    await call.until(lambda: call.key.gate.key == "down")
    assert call.key.move("disarm", "shortcut") == ()  # a Shift typed at the desk
    assert (call.key.gate.key, call.key.gate.place) == ("down", "phone")


@pytest.mark.outside
async def test_what_hands_says_is_played_on_the_phone(call: Call) -> None:
    speech = (np.full(24000 // 10, 6000, dtype=np.int16)).tobytes()  # 100 ms at the played rate
    await asyncio.wait_for(call.phone.play(speech), 5)
    await call.until(lambda: any(np.abs(frame.to_ndarray()).max() > 1000 for frame in call.page.played))


# Every line of the transcript there is, as the page is told it.
LINES: list[Line] = [Heard("Is the parser fixed?"), Saying("It is.", 15.0), Spoken(), Saying("Its tests pass.", 12.5), BargeIn()]
# All a turn answered from the phone tells the page, in its order: the clip its press opened, as the gate's first turn,
# released, and the turn's milestones.
PRESSED = Clip(3, "phone button")
TOLD: list[Told] = [ClipOpened(PRESSED, 0), ClipReleased(PRESSED), ClipDiscarded(PRESSED), *get_args(Milestone)]


@pytest.mark.outside
async def test_the_page_is_told_each_milestone_of_its_turn_and_each_line_of_the_transcript_and_the_call_counts_them(call: Call) -> None:
    call.page.send("press")
    await call.until(lambda: call.key.gate.key == "down")
    for told in TOLD:
        call.phone.tell(told)
    for line in LINES:
        call.phone.tell(line)
    await call.until(lambda: len(call.page.told) == len(TOLD) + len(LINES))
    assert [json.loads(cast(str, told)) for told in call.page.told] == [
        {"kind": "opened", "press": 1, "clip": 3},
        {"kind": "milestone", "milestone": "released", "clip": 3},
        {"kind": "milestone", "milestone": "discarded", "clip": 3},
        *({"kind": "milestone", "milestone": milestone} for milestone in get_args(Milestone)),
        {"kind": "heard", "text": "Is the parser fixed?"},
        {"kind": "saying", "text": "It is.", "chars_per_sec": 15.0},
        {"kind": "spoken"},
        {"kind": "saying", "text": "Its tests pass.", "chars_per_sec": 12.5},
        {"kind": "bargein"},
    ]
    call.phone.hang_up("stopped")
    [event] = calls(call.recorded)
    assert (left(event).told, left(event).lines) == (len(TOLD), len(LINES))


@pytest.mark.outside
async def test_each_press_is_told_the_clip_of_the_turn_it_opened_whenever_that_clip_is_told_and_no_other(call: Call) -> None:
    """A tap, and a press made before the tap's clip is told: each is bound to the gate's turn it opened as it arrived."""
    for said in ["press", release_message(1, "button"), "press"]:
        call.page.send(said)
    await call.until(lambda: call.key.gate.turn == 1 and call.key.gate.key == "down")
    for told in [ClipOpened(Clip(8, "shortcut"), 7), ClipOpened(Clip(5, "phone button"), 1), ClipOpened(Clip(4, "phone button"), 0)]:
        call.phone.tell(told)
    await call.until(lambda: len(call.page.told) == 2)
    assert [json.loads(cast(str, told)) for told in call.page.told] == [{"kind": "opened", "press": 2, "clip": 5}, {"kind": "opened", "press": 1, "clip": 4}]


@pytest.mark.outside
async def test_each_press_is_answered_once_under_its_own_number_as_opened_or_as_unopened_with_why(call: Call) -> None:
    for said in ["press", release_message(1, "button"), "press"]:
        call.page.send(said)
    await call.until(lambda: call.key.gate.turn == 1 and call.key.gate.key == "down")
    unopened = TurnUnopened(0)
    for told in [unopened, unopened, ClipOpened(Clip(5, "phone button"), 1), ClipOpened(Clip(5, "phone button"), 1), TurnUnopened(1)]:
        call.phone.tell(told)
    await call.until(lambda: len(call.page.told) == 2)
    # A turn that is not one of the page's presses, the desk's, is nothing of the page's.
    call.phone.tell(TurnUnopened(7))
    call.phone.hang_up("stopped")
    assert [json.loads(cast(str, told)) for told in call.page.told] == [
        {"kind": "unopened", "press": 1, "reason": "unheard", "why": UNHEARD},
        {"kind": "opened", "press": 2, "clip": 5},
    ]


@asynccontextmanager
async def hearing(call: Call) -> AsyncGenerator[list[GateWritten | KeyedAudio]]:
    """The pipeline's input from the call, fed to a clip owner whose observer tells the call's page, as hands' pipeline is
    wired: what it was given, in order. A clip it sends is transcribed to nothing."""
    owner = ClipOwner(SYSTEM, Scripted([None]), (), call.recorded.append)
    given: list[GateWritten | KeyedAudio] = []
    async with running([owner], [LatencyObserver(SYSTEM, owner, call.phone.tell)]) as run:

        async def feed() -> None:
            while True:
                given.append(await call.received.get())
                await run.worker.queue_frame(given[-1])

        feeding = asyncio.create_task(feed())
        try:
            yield given
        finally:
            feeding.cancel()


@pytest.mark.outside
async def test_a_press_and_release_with_no_audio_between_them_are_answered_unopened_and_the_next_press_under_its_own_number(call: Call) -> None:
    async with hearing(call):
        # The turn nothing was heard in is made by the order of the page's messages: no audio is sent between its two buttons.
        for said in [quiet_message(960), "press", release_message(1, "button"), quiet_message(960), "press", LOUD, release_message(2, "button"), quiet_message(960)]:
            call.page.send(said)
        await call.until(lambda: len(call.page.told) == 3)
    assert [json.loads(cast(str, told)) for told in call.page.told] == [
        {"kind": "unopened", "press": 1, "reason": "unheard", "why": UNHEARD},
        {"kind": "opened", "press": 2, "clip": 1},
        {"kind": "milestone", "milestone": "released", "clip": 1},
    ]


@pytest.mark.outside
async def test_a_clip_thrown_away_is_told_discarded_naming_it_and_never_released(call: Call) -> None:
    async with hearing(call) as given:
        for said in [quiet_message(960), "press", LOUD]:
            call.page.send(said)
        await call.until(lambda: any(gate.key == "down" and any(frame.audio) for gate, frame in captured_under(given)))
        call.key.end(call.key.gate.turn, "drop", "phone button")
        call.page.send(quiet_message(960))
        await call.until(lambda: len(call.page.told) == 2)
    assert [json.loads(cast(str, told)) for told in call.page.told] == [
        {"kind": "opened", "press": 1, "clip": 1},
        {"kind": "milestone", "milestone": "discarded", "clip": 1},
    ]


async def test_a_milestone_with_no_call_up_is_told_to_nobody() -> None:
    """A turn taken at the desk passes the same milestones, and no page is waiting on it."""
    phone = Phone(SYSTEM, PushToTalk(SYSTEM, lambda _: None), heard_rate=16000, played_rate=24000, record=lambda _: None, speaking=lambda: False)
    phone.tell(ClipReleased(Clip(1, "shortcut")))


def test_a_press_is_answered_with_the_clip_its_turn_opened_or_with_why_it_opened_none() -> None:
    assert answer(2, ClipOpened(Clip(5, "phone button"), 1)) == Opened(2, 5)
    assert answer(1, TurnUnopened(0)) == Unopened(1, "unheard")


def test_the_page_knows_every_milestone_hands_tells_it() -> None:
    """The page says what each milestone means by name, and names one it does not know as an error on its face."""
    page = resources.files("hands.voice").joinpath("call.js").read_text()
    table = page[page.index("const TOLD = {") : page.index("};", page.index("const TOLD = {"))]
    assert [milestone for milestone in ("released", "discarded", *get_args(Milestone)) if f'"{milestone}": ' not in table] == []


def test_the_page_knows_every_reason_hands_opens_no_turn_for() -> None:
    page = resources.files("hands.voice").joinpath("call.js").read_text()
    table = page[page.index("const UNOPENED = {") : page.index("};", page.index("const UNOPENED = {"))]
    reasons = [reason for member in get_args(UnopenedReason) for reason in get_args(member)]
    assert reasons != [] and [reason for reason in reasons if f'"{reason}": ' not in table] == []


def test_the_page_knows_every_line_of_the_transcript_hands_tells_it() -> None:
    page = resources.files("hands.voice").joinpath("call.js").read_text()
    table = page[page.index("const LINES = {") : page.index("\n};", page.index("const LINES = {"))]
    assert [kind(line) for line in get_args(Line) if f'"{kind(line)}": ' not in table] == []


@pytest.mark.outside
async def test_the_page_hanging_up_puts_hands_back_at_the_desk_and_ends_what_was_playing(call: Call) -> None:
    call.page.send("press")
    await call.until(lambda: call.key.gate.key == "down")
    playing = call.phone.play(bytes(24000 * 2 * 60))  # a minute that will never be heard
    call.page.channel.close()
    await call.until(lambda: call.key.gate.place == "desk")
    # The clip open at the phone is sent as it stands.
    assert (call.key.gate.key, call.key.gate.ended) == ("up", ("sent",))
    await asyncio.wait_for(playing, 1)
    [event] = calls(call.recorded)
    assert (event.outcome, event.parent_id, event.facts["remote"]) == ("ok", None, "192.168.7.20")
    ended = left(event)
    assert ended.reason == "hung up" and 0 < ended.arrived_ms <= event.duration_ms
    # A call whose page was told nothing, held nothing back, and sent nothing unreadable says so: zero, written down.
    assert (ended.told, ended.lines, ended.held_back, ended.rejected) == (0, 0, 0, 0)


@pytest.mark.outside
async def test_a_newer_call_replaces_the_one_before_it_once_it_connects(call: Call) -> None:
    page, offer = await a_page()
    answer = await answered(call.phone, offer, "100.66.66.10")
    # Answered, not yet connected: the call that is up is still the one hands is at.
    assert calls(call.recorded) == []
    await page.peer.setRemoteDescription(answer)
    await call.until(lambda: bool(calls(call.recorded)))
    [replaced] = calls(call.recorded)
    assert (replaced.outcome, replaced.facts["remote"], left(replaced).reason) == ("ok", "192.168.7.20", "replaced")
    assert call.key.gate.place == "phone"
    await page.peer.close()


async def test_an_offer_that_never_connects_moves_nothing_and_is_let_go_of_by_the_next() -> None:
    key, recorded = PushToTalk(SYSTEM, lambda _: None), list[Entry]()
    phone = Phone(SYSTEM, key, heard_rate=16000, played_rate=24000, record=recorded.append, speaking=lambda: False)
    unheard, offer = await a_page()
    await phone.answer(offer, "192.168.7.21", begun(SYSTEM))  # its page never takes the answer
    assert key.gate.place == "desk" and recorded == []
    page, offer = await a_page()
    await phone.answer(offer, "192.168.7.22", begun(SYSTEM))
    [older] = calls(recorded)
    assert (older.outcome, dict(older.facts)) == ("ok", {"remote": "192.168.7.21", "asked": FIRST, "ended": CallUnreached("replaced")})
    await phone.stop()
    [_, newer] = calls(recorded)
    assert (newer.outcome, dict(newer.facts)) == ("ok", {"remote": "192.168.7.22", "asked": FIRST, "ended": CallUnreached("stopped")})
    await unheard.peer.close()
    await page.peer.close()


@dataclass
class Announced:
    """A call hands answered, and the page's channel as aiortc announces it to hands: what the page says is emitted on it as
    aiortc emits what reaches it, with no connection under it."""

    phone: Phone
    key: PushToTalk
    recorded: list[Entry]
    channel: RTCDataChannel

    def says(self, *said: bytes | str) -> None:
        for each in said:
            self.channel.emit("message", each)


@asynccontextmanager
async def announced(first: bytes | str | None = None) -> AsyncGenerator[Announced, None]:
    """A call answered and its channel announced to hands, the page's `first` message emitted on it in the same step."""
    phone, key, recorded = a_phone()
    page, offer = await a_page()
    await answered(phone, offer, "192.168.7.23")
    peer = phone._offered.peer  # pyright: ignore[reportPrivateUsage, reportOptionalMemberAccess]
    # As aiortc's SCTP transport announces a channel the page opened: made from the OPEN, open at once, and emitted.
    channel = RTCDataChannel(peer.sctp, RTCDataChannelParameters(label="talk", ordered=True, id=1), False)  # pyright: ignore[reportArgumentType]
    channel._setReadyState("open")  # pyright: ignore[reportPrivateUsage]
    up = Announced(phone, key, recorded, channel)
    peer.emit("datachannel", channel)
    if first is not None:
        up.says(first)
    try:
        yield up
    finally:
        await phone.stop()
        await page.peer.close()


async def test_what_the_page_sends_as_its_channel_opens_is_heard_though_it_comes_in_the_step_the_channel_is_announced() -> None:
    # As aiortc's SCTP transport releases the channel's OPEN and the page's first message together, after a loss held the
    # one behind the other: it announces the channel and emits the message on it in one step, with no turn of the loop
    # between them.
    async with announced("press") as up:
        assert up.key.gate.place == "phone" and up.key.gate.turn_open


async def test_a_release_ends_the_turn_its_press_opened_and_a_release_of_a_turn_already_over_ends_nothing_whatever_is_open() -> None:
    async with announced() as up:
        up.says("press", release_message(1, "button"), "press")
        assert (up.key.gate.ended, up.key.gate.turn_open) == (("sent",), True)
        up.says(release_message(1, "button"))
        assert (up.key.gate.ended, up.key.gate.turn_open) == (("sent",), True)
        up.says(release_message(2, "button"))
        assert (up.key.gate.ended, up.key.gate.turn_open) == (("sent", "sent"), False)


async def test_a_release_of_a_wakes_press_sends_the_wakes_turn() -> None:
    async with announced() as up:
        up.says(level_message("wake word"), wake_message())
        assert up.key.gate.position == Open(PHONE_WAKE)
        up.says(release_message(1, "button"))
        assert (up.key.gate.ended, up.key.gate.turn_open) == (("sent",), False)


async def test_a_release_of_a_press_the_page_never_made_is_refused_counted_and_ends_nothing() -> None:
    async with announced("press") as up:
        up.says(release_message(2, "button"))
        assert up.key.gate.turn_open
    assert (left(calls(up.recorded)[0]).rejected, events(up.recorded, "phone.release")) == (1, [])


async def test_each_release_is_its_own_event_with_its_press_why_the_page_let_go_and_what_it_ended() -> None:
    async with announced() as up:
        # A wake at the desk's level opens no turn; a press opens one, which its release ends; a release of it again comes
        # after its turn is over; and each press after it is let go of for each other reason the page has.
        up.says(wake_message(), release_message(1, "suspended"), "press", release_message(2, "button"), release_message(2, "interrupted"))
        up.says("press", release_message(3, "cancelled"), "press", release_message(4, "hidden"))
        assert (up.key.gate.ended, up.key.gate.turn_open) == (("sent", "sent", "sent"), False)
    released = [(event.outcome, event.facts["press"], event.facts["cause"], event.facts["turn"]) for event in events(up.recorded, "phone.release")]
    assert released == [("ok", 1, "suspended", "none"), ("ok", 2, "button", "ended"), ("ok", 2, "interrupted", "over"), ("ok", 3, "cancelled", "ended"), ("ok", 4, "hidden", "ended")]


async def test_a_handler_of_hands_own_that_raises_ends_the_call_errored_in_its_step_and_raises_nothing_into_aiortc(errors: list[str]) -> None:
    def broken(_: Framed) -> None:
        raise RuntimeError("a follower's own fault")

    async with announced() as up:
        up.phone.follow(broken)
        # Emitted as aiortc emits what reaches the channel, a press behind the audio in the same step: what the handler raised
        # does not come back into aiortc, and nothing after it is heard for the call hands has ended.
        up.says(LOUD, "press")
        assert (up.key.gate.place, up.key.gate.turn_open) == ("desk", False)
        [event] = calls(up.recorded)
    assert (event.outcome, event.error, left(event).reason) == ("failed", "RuntimeError: a follower's own fault", "errored")
    assert any("broken" in line for line in event.stacktrace)
    assert taken(errors) == ["hands' own handling of the phone's call raised"]


async def test_a_close_of_a_calls_connection_that_raises_is_said(errors: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    async with announced() as up:
        peer = up.phone._call.peer  # pyright: ignore[reportPrivateUsage, reportOptionalMemberAccess]
        close = peer.close

        async def raising() -> None:
            await close()
            raise RuntimeError("aiortc's own fault")

        monkeypatch.setattr(peer, "close", raising)
        up.phone.hang_up("hung up")
        # The close is hands' to hold, and nothing awaits it to raise to: stopping waits it out, and it is said as it raises.
        await up.phone.stop()
        assert taken(errors) == ["closing a phone call's connection raised"]


async def test_each_report_of_the_pages_microphone_is_its_own_event_in_the_browsers_states_and_ends_no_turn() -> None:
    reports = [
        {"kind": "microphone", "state": "running"},
        {"kind": "microphone", "state": "suspended", "why": None},
        {"kind": "microphone", "state": "interrupted", "why": "NotAllowedError: the browser asked for a gesture"},
    ]
    async with announced("press") as up:
        up.says(*map(json.dumps, reports))
        assert up.key.gate.turn_open
        recorded = [(event.outcome, event.facts["state"], event.error) for event in events(up.recorded, "phone.microphone")]
    assert recorded == [("ok", "running", None), ("ok", "suspended", None), ("failed", "interrupted", "NotAllowedError: the browser asked for a gesture")]


@pytest.mark.parametrize(
    "report",
    [
        {"kind": "microphone", "state": "running", "why": "NotAllowedError"},
        {"kind": "microphone", "state": "closed", "why": None},
        {"kind": "microphone", "state": "unwoken", "why": "NotAllowedError"},
        {"kind": "microphone"},
    ],
)
def test_a_report_of_the_microphone_in_no_state_the_browser_has_is_refused(report: dict[str, object]) -> None:
    with pytest.raises(Rejected):
        parse_said(json.dumps(report), 48000, 0)


@pytest.mark.parametrize(
    "said",
    [
        json.dumps({"kind": "release", "cause": "button"}),
        json.dumps({"kind": "release", "press": 0, "cause": "button"}),
        release_message(3, "button"),
        json.dumps({"kind": "release", "press": 1}),
        json.dumps({"kind": "release", "press": 1, "cause": "closed"}),
        "release",
    ],
)
def test_a_release_that_names_no_press_of_the_pages_or_no_cause_the_page_has_is_refused(said: str) -> None:
    with pytest.raises(Rejected):
        parse_said(said, 48000, 2)


async def connected(phone: Phone, asked: Asked, remote: str = "192.168.7.30") -> Page:
    """A page `asked` called from `remote`, answered, and hands at it."""
    page, offer = await a_page(asked)
    await page.peer.setRemoteDescription(await answered(phone, offer, remote))
    async with asyncio.timeout(10):
        while not (page.opened.is_set() and phone._call is not None and phone._call.asked == asked):  # pyright: ignore[reportPrivateUsage]
            await asyncio.sleep(0.01)
    return page


@pytest.mark.outside
async def test_a_page_resuming_its_own_dropped_call_is_answered_and_takes_its_place(call: Call) -> None:
    """hands may not yet have noticed the call the page lost: the page's own stale call gives way to it."""
    page = await connected(call.phone, Asked(FIRST.page, "resume"))
    [stale] = calls(call.recorded)
    assert (stale.facts["asked"], left(stale).reason) == (FIRST, "replaced")
    assert call.key.gate.place == "phone"
    await page.peer.close()


@pytest.mark.outside
async def test_a_page_resuming_while_another_page_has_the_call_is_declined_and_moves_nothing(call: Call) -> None:
    other = Asked("another page", "resume")
    _, offer = await a_page(other)
    assert await call.phone.answer(offer, "192.168.7.31", begun(SYSTEM)) == CallDeclined()
    [declined] = calls(call.recorded)
    assert (declined.outcome, dict(declined.facts)) == ("ok", {"remote": "192.168.7.31", "asked": other, "ended": CallDeclined()})
    # The page that had the call still has it, and still speaks for it.
    assert call.key.gate.place == "phone"
    call.page.send("press")
    await call.until(lambda: call.key.gate.key == "down")


async def test_a_page_resuming_while_another_page_has_an_offer_in_is_declined() -> None:
    """The user just pressed Connect on the other page: a page calling again on its own never takes that from them."""
    key, recorded = PushToTalk(SYSTEM, lambda _: None), list[Entry]()
    phone = Phone(SYSTEM, key, heard_rate=16000, played_rate=24000, record=recorded.append, speaking=lambda: False)
    pressed, offer = await a_page()
    await phone.answer(offer, "192.168.7.32", begun(SYSTEM))
    _, resumed = await a_page(Asked("another page", "resume"))
    assert await phone.answer(resumed, "192.168.7.33", begun(SYSTEM)) == CallDeclined()
    assert phone._offered is not None and phone._offered.asked == FIRST  # pyright: ignore[reportPrivateUsage]
    await phone.stop()
    await pressed.peer.close()


async def test_a_resume_answered_alongside_a_press_never_takes_the_phone_from_it() -> None:
    """A press put in while a resume is still being answered is the page in the user's hand, whichever finishes first."""
    key, recorded = PushToTalk(SYSTEM, lambda _: None), list[Entry]()
    phone = Phone(SYSTEM, key, heard_rate=16000, played_rate=24000, record=recorded.append, speaking=lambda: False)
    resumed, resume = await a_page(Asked("another page", "resume"))
    pressed, take = await a_page()
    # The resume finishes answering after the press is put in.
    _, declined = await asyncio.gather(phone.answer(take, "192.168.7.35", begun(SYSTEM)), phone.answer(resume, "192.168.7.34", begun(SYSTEM)))
    assert declined == CallDeclined()
    assert phone._offered is not None and phone._offered.asked == FIRST  # pyright: ignore[reportPrivateUsage]
    await phone.stop()
    await resumed.peer.close()
    await pressed.peer.close()

@pytest.mark.outside
async def test_a_page_resuming_with_no_call_up_is_answered() -> None:
    key, recorded = PushToTalk(SYSTEM, lambda _: None), list[Entry]()
    phone = Phone(SYSTEM, key, heard_rate=16000, played_rate=24000, record=recorded.append, speaking=lambda: False)
    asked = Asked("a page hands restarted under", "resume")
    page = await connected(phone, asked)
    phone.hang_up("stopped")
    [event] = calls(recorded)
    assert (event.facts["asked"], left(event).reason) == (asked, "stopped")
    await page.peer.close()


@pytest.mark.outside
async def test_a_page_taking_the_phone_takes_it_from_another_page(call: Call) -> None:
    page = await connected(call.phone, Asked("another page", "take"))
    [replaced] = calls(call.recorded)
    assert (replaced.facts["asked"], left(replaced).reason) == (FIRST, "replaced")
    await page.peer.close()


@pytest.mark.outside
async def test_a_message_that_is_neither_audio_nor_the_button_is_said_and_moves_nothing(call: Call) -> None:
    errors: list[str] = []
    sink = logger.add(lambda message: errors.append(str(message)), level="ERROR")
    try:
        call.page.send("wave")
        await call.until(lambda: bool(errors))
    finally:
        logger.remove(sink)
    assert "'wave'" in errors[0]
    assert call.key.gate.key == "up"


# What a page that is never silent sends around one press: its first messages are held back (960 samples is 20 ms at 48 kHz,
# 1024 what a page cuts there), then a turn, then held back again.
HELD_BACK = [960, 1024, 1024]


def around_a_press(held: Callable[[int], bytes | str]) -> list[bytes | str]:
    """What such a page sends around one press, each message it held back as `held` writes a count of samples."""
    return [*map(held, HELD_BACK), "press", LOUD, LOUD, release_message(1, "button"), *map(held, HELD_BACK)]


def zero_audio(samples: int) -> bytes:
    """The audio a count of `samples` stands for: that many samples of silence, 16-bit."""
    return bytes(2 * samples)


async def heard_from(script: Sequence[bytes | str]) -> list[tuple[str, int, int, int, bytes]]:
    """What the pipeline hears of `script` sent by a page on a call of its own, each frame with the gate as it was."""
    async with calling() as up:
        for said in [*script, "press"]:
            up.page.send(said)
        # The last press is the script's end: the channel is ordered, so everything before it has been heard.
        await up.until(lambda: up.phone.moves.qsize() == script.count("press") + script.count(release_message(1, "button")) + 1)
        return [(gate.key, gate.ended.count("sent"), gate.turn, frame.sample_rate, frame.audio) for gate, frame in captured_under(up.drain())]


@pytest.mark.outside
async def test_a_quiet_is_heard_as_the_zero_audio_it_counts_and_a_turn_around_it_is_heard_as_ever() -> None:
    held = await heard_from(around_a_press(quiet_message))
    zeros = await heard_from(around_a_press(zero_audio))
    assert held == zeros
    keys = [key for key, *_ in held]
    # Silence before the turn, the turn's own audio, and silence after it that closes it.
    assert keys[0] == "up" and "down" in keys and keys[-1] == "up"
    assert {rate for _, _, _, rate, _ in held} == {16000}
    assert all(any(audio) for key, _, _, _, audio in held if key == "down")
    assert all(not any(audio) for key, _, _, _, audio in held if key == "up")
    assert [sent for _, sent, _, _, _ in held][-1] == 1


@pytest.mark.outside
async def test_a_call_that_sends_only_quiet_messages_is_not_hung_up_for_sending_nothing() -> None:
    clock = VirtualClock()
    async with calling(clock) as up:
        due = phone_module.QUIET_SECS
        await clock.scheduled(due)
        # Each quiet comes a little before the call would be let go, four times the span in all.
        for _ in range(4):
            clock.advance(phone_module.QUIET_SECS - 0.5)
            up.page.send(quiet_message(1024))
            due = clock.now() + phone_module.QUIET_SECS
            await clock.scheduled(due)
        assert up.key.gate.place == "phone"
        assert calls(up.recorded) == []
        # And the same call, sent nothing for the span, is let go: the watch above was running.
        clock.advance(phone_module.QUIET_SECS)
        await up.until(lambda: up.key.gate.place == "desk")
        assert left(calls(up.recorded)[0]).reason == "went quiet"


# What one message of the page's may hold, or count in a `quiet`, at a call's rate: 100 ms.
LARGEST_MESSAGE = [(48000, 4800), (44100, 4410), (16000, 1600)]
UNREADABLE_QUIETS = [
    json.dumps({"kind": "quiet", "samples": samples})
    for samples in (0, -1, 1.5, 1024.0, "1024", True, None, [1024], 4801, 144000)
] + ['{"kind": "quiet"}', '{"kind": "loud", "samples": 1024}', '{"samples": 1024}', "[1024]", "1024", "quiet", "{", f'{{"kind": "quiet", "samples": {"9" * 5000}}}', "[" * 100000]
UNREADABLE_AUDIO = [b"", b"\x01", b"\x01\x02\x03", bytes(2 * 4801)]


@pytest.mark.parametrize("said", [*UNREADABLE_QUIETS, *UNREADABLE_AUDIO, 7, None])
def test_what_the_page_sends_that_is_not_audio_a_quiet_or_the_button_is_not_read(said: object) -> None:
    with pytest.raises(Rejected):
        parse_said(said, 48000, 0)


@pytest.mark.parametrize(("rate", "most"), LARGEST_MESSAGE)
def test_audio_and_a_quiet_are_read_from_one_sample_up_to_what_one_message_may_hold(rate: int, most: int) -> None:
    for samples in (1, most):
        assert parse_said(quiet_message(samples), rate, 0) == Quiet(samples)
        assert parse_said(bytes(2 * samples), rate, 0) == bytes(2 * samples)
    with pytest.raises(Rejected):
        parse_said(quiet_message(most + 1), rate, 0)
    with pytest.raises(Rejected):
        parse_said(bytes(2 * (most + 1)), rate, 0)


@pytest.mark.parametrize("samples", [0, -1])
def test_a_quiet_that_counts_no_samples_is_not_made(samples: int) -> None:
    with pytest.raises(Rejected):
        Quiet(samples)


def test_audio_is_read_whole_a_press_as_the_move_it_makes_and_a_release_as_the_press_it_lets_go_of() -> None:
    assert parse_said(LOUD, 48000, 0) == LOUD
    assert (parse_said("press", 48000, 0), parse_said(release_message(1, "button"), 48000, 1)) == ("start", phone_module.Release(1, "button"))


@pytest.mark.outside
@pytest.mark.parametrize("said", ["wave", quiet_message(4801), quiet_message(0), b"\x01\x02\x03"])
async def test_what_hands_cannot_read_is_said_makes_no_silence_and_is_counted_on_the_call(call: Call, said: bytes | str) -> None:
    errors: list[str] = []
    sink = logger.add(lambda message: errors.append(str(message)), level="ERROR")
    try:
        call.page.send(said)
        await call.until(lambda: bool(errors))
    finally:
        logger.remove(sink)
    assert captured_under(call.drain()) == []
    assert call.key.gate.place == "phone"
    await call.phone.stop()
    [event] = calls(call.recorded)
    assert (left(event).rejected, left(event).held_back) == (1, 0)


@pytest.mark.outside
async def test_a_page_that_sends_only_what_hands_cannot_read_is_hung_up_as_one_that_sends_nothing() -> None:
    clock = VirtualClock()
    async with calling(clock) as up:
        await clock.scheduled(phone_module.QUIET_SECS)
        up.page.send(quiet_message(0))
        await up.until(lambda: up.phone._call is not None and up.phone._call.rejected == 1)  # pyright: ignore[reportPrivateUsage]
        clock.advance(phone_module.QUIET_SECS)
        await up.until(lambda: up.key.gate.place == "desk")
        assert left(calls(up.recorded)[0]).rejected == 1


@pytest.mark.outside
async def test_the_call_says_how_many_samples_its_page_held_back() -> None:
    async with calling() as up:
        for samples in HELD_BACK:
            up.page.send(quiet_message(samples))
        await up.until(lambda: up.phone._call is not None and up.phone._call.held_back == sum(HELD_BACK))  # pyright: ignore[reportPrivateUsage]
        await up.phone.stop()
        assert left(calls(up.recorded)[0]).held_back == sum(HELD_BACK)


@pytest.mark.outside
async def test_a_quiet_hands_cannot_read_leaves_what_is_heard_as_if_it_had_not_been_sent() -> None:
    readable = [*map(quiet_message, HELD_BACK)]
    assert await heard_from([quiet_message(4801), *readable]) == await heard_from(readable)


def an_offer(rate: object) -> dict[str, object]:
    return {"sdp": "v=0", "type": "offer", "rate": rate, "page": "a page", "claim": "take"}


@pytest.mark.parametrize("rate", [3000, 44100, 48000, 768000])
def test_an_offer_is_read_at_the_rates_a_browsers_microphone_runs_at(rate: int) -> None:
    assert phonepage.parse_offer(an_offer(rate)).rate == rate


@pytest.mark.parametrize("rate", [True, 0, -48000, 2999, 768001, 1_000_000_000, 48000.0, "48000", None])
def test_an_offer_at_any_other_rate_is_not_read(rate: object) -> None:
    with pytest.raises(Rejected):
        phonepage.parse_offer(an_offer(rate))


Served = tuple[TestClient[web.Request, web.Application], Phone, PushToTalk, list[Entry]]


def offered(offer: Offer) -> str:
    """`offer` as the page posts it."""
    return json.dumps({"sdp": offer.sdp, "type": "offer", "rate": offer.rate, "page": offer.asked.page, "claim": offer.asked.claim})


@pytest.fixture
async def page_server(tmp_path: Path) -> AsyncGenerator[Served, None]:
    key, recorded, home = PushToTalk(SYSTEM, lambda _: None), list[Entry](), Home(tmp_path)
    phone = Phone(SYSTEM, key, heard_rate=16000, played_rate=24000, record=recorded.append, speaking=lambda: False)
    client = TestClient(TestServer(phone_pages(SYSTEM, FakeChildren(SYSTEM), phone, IdleBrain(), nobody_types, SummaryStore(Summaries(home.summaries)), home.audit, KEY, recorded.append, {}, unused_gallery(), *unused_wake(home))))
    await client.start_server()
    yield client, phone, key, recorded
    await phone.stop()
    await client.close()



@pytest.mark.outside
async def test_the_app_is_served_to_anyone_at_every_path_of_its_views_and_never_kept(page_server: Served) -> None:
    client, _, _, _ = page_server
    app = app_page()
    for path in APP_PATHS:
        shown = await client.get(path)
        assert (shown.status, shown.content_type, shown.headers["Cache-Control"], await shown.text()) == (200, "text/html", "no-store", app)


class _Links(HTMLParser):
    """The links of a document: each one's attributes, and the text it says."""

    def __init__(self) -> None:
        super().__init__()
        self.links: list[tuple[dict[str, str | None], str]] = []
        self._inside = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            self.links.append((dict(attrs), ""))
            self._inside = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "a":
            self._inside = False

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
        assert (attrs.get("data-view"), attrs.get("target")) == ((entry.view, None) if isinstance(entry, InApp) else (None, "_blank"))
    assert [name for name in APP_SCRIPTS if name.startswith("views/")] == [f"views/{entry.view}.js" for entry in ROW if isinstance(entry, InApp)]


@pytest.mark.outside
async def test_every_script_the_app_is_made_of_is_served_to_anyone_and_never_kept(page_server: Served) -> None:
    client, _, _, _ = page_server
    for name in APP_SCRIPTS:
        served = await client.get(f"/{name}")
        assert (served.status, served.content_type, served.headers["Cache-Control"]) == (200, "text/javascript", "no-store")
        assert await served.text() == resources.files("hands.voice").joinpath(name).read_text()


@pytest.mark.outside
async def test_the_script_the_pages_ask_hands_through_is_served_to_anyone_and_never_kept(page_server: Served) -> None:
    client, _, _, _ = page_server
    served = await client.get("/hands.js")
    assert (served.status, served.content_type, served.headers["Cache-Control"]) == (200, "text/javascript", "no-store")
    assert await served.text() == resources.files("hands.voice").joinpath("hands.js").read_text()


@pytest.mark.outside
async def test_an_offer_without_the_phone_key_is_refused_and_recorded(page_server: Served) -> None:
    client, phone, key, recorded = page_server
    page, offer = await a_page()
    body = offered(offer)
    refused = await client.post("/offer", data=body, headers={"Authorization": "Bearer guessed"})
    assert refused.status == 401
    [event] = calls(recorded)
    assert (event.outcome, event.error, event.parent_id) == ("failed", "offered without the phone's key", None)
    assert dict(event.facts) == {"remote": "127.0.0.1", "ended": CallRefused("offered without the phone's key")}
    # Nothing from the phone moved the gate or was received: with no call, hands is at the desk, and the gate as it began.
    assert phone.moves.empty() and key.gate == Gate()
    taken = await client.post("/offer", data=body, headers={"Authorization": f"Bearer {KEY}"})
    assert taken.status == 200
    await page.peer.setRemoteDescription(RTCSessionDescription(**await taken.json()))
    async with asyncio.timeout(10):
        while key.gate.place != "phone":
            await asyncio.sleep(0.01)
    phone.hang_up("hung up")
    [_, up] = calls(recorded)
    assert (up.facts["remote"], left(up).reason) == ("127.0.0.1", "hung up")
    await page.peer.close()


@pytest.mark.outside
async def test_an_offer_that_is_no_offer_is_refused_and_is_one_event_saying_why(page_server: Served) -> None:
    client, _, _, recorded = page_server
    refused = await client.post("/offer", data="{}", headers={"Authorization": f"Bearer {KEY}"})
    assert refused.status == 400
    [event] = calls(recorded)
    assert (event.outcome, event.error, event.facts["ended"]) == ("failed", await refused.text(), CallRefused(await refused.text()))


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
async def test_an_offer_that_does_not_say_which_page_asks_what_is_refused(page_server: Served, body: dict[str, object]) -> None:
    client, _, _, recorded = page_server
    refused = await client.post("/offer", data=json.dumps(body), headers={"Authorization": f"Bearer {KEY}"})
    assert refused.status == 400
    [event] = calls(recorded)
    assert event.facts["ended"] == CallRefused(await refused.text())


@pytest.mark.outside
async def test_a_resume_the_page_server_declines_is_a_conflict_the_page_can_tell_apart(page_server: Served) -> None:
    client, _, key, recorded = page_server
    taker, offer = await a_page()
    taken = await client.post("/offer", data=offered(offer), headers={"Authorization": f"Bearer {KEY}"})
    await taker.peer.setRemoteDescription(RTCSessionDescription(**await taken.json()))
    async with asyncio.timeout(10):
        while key.gate.place != "phone":
            await asyncio.sleep(0.01)
    _, resumed = await a_page(Asked("another page", "resume"))
    declined = await client.post("/offer", data=offered(resumed), headers={"Authorization": f"Bearer {KEY}"})
    assert declined.status == 409
    assert calls(recorded)[-1].facts["ended"] == CallDeclined()
    await taker.peer.close()


@pytest.mark.outside
async def test_an_offer_whose_body_cannot_be_read_is_one_failed_event_saying_what_raised(page_server: Served) -> None:
    client, _, _, recorded = page_server
    unread = await client.post("/offer", data=b"\xff\xfe", headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json; charset=utf-8"})
    assert unread.status == 500
    [event] = calls(recorded)
    assert (event.outcome, dict(event.facts)) == ("failed", {"remote": "127.0.0.1"})
    assert event.error is not None and event.error.startswith("UnicodeDecodeError") and event.stacktrace


async def test_an_offer_hands_cannot_answer_is_one_failed_event_and_raises() -> None:
    recorded: list[Entry] = []
    phone = Phone(SYSTEM, PushToTalk(SYSTEM, lambda _: None), heard_rate=16000, played_rate=24000, record=recorded.append, speaking=lambda: False)
    with pytest.raises(ValueError):
        await phone.answer(Offer("not a session description", "offer", PAGE_RATE, FIRST), "192.168.7.23", begun(SYSTEM))
    [event] = calls(recorded)
    assert (event.outcome, dict(event.facts)) == ("failed", {"remote": "192.168.7.23", "asked": FIRST})
    assert event.error is not None and event.error.startswith("ValueError") and event.stacktrace


class Desk:
    """The desk's speaker stream, kept: what was written to it."""

    def __init__(self) -> None:
        self.written: list[bytes] = []

    def write(self, audio: bytes, synthesis: Synthesis | None) -> None:
        self.written.append(audio)

    def end(self, end: Ended) -> None:
        pass

    def get_output_latency(self) -> float:
        return 0.0

    def counts(self) -> dict[str, int]:
        return {"pulled": 0, "unwritten": 0}

    def start_stream(self) -> None: ...
    def stop_stream(self) -> None: ...
    def close(self) -> None: ...


@pytest.fixture
async def a_transport(call: Call) -> AsyncGenerator[tuple[KeyedAudioTransport, Desk], None]:
    """The keyed transport on the call's gate and phone, its desk stream kept, and cleaned up as the test ends, which ends
    its stream's writer."""
    echo = EchoCanceller(passing())
    transport = KeyedAudioTransport(SYSTEM, LocalAudioTransportParams(audio_in_enabled=True, audio_out_enabled=True), call.key, call.phone, lambda _: None, echo=echo, next_echo=lambda: EchoCanceller(passing()))
    desk = Desk()
    transport.output().attach(cast(PortAudio, SimpleNamespace()), Output(desk, "MacBook Pro Speakers", echo))
    microphone = transport.input()
    microphone._sample_rate = 16000  # pyright: ignore[reportPrivateUsage]  # as setup sets it
    microphone.get_event_loop = asyncio.get_running_loop
    yield transport, desk
    await transport.output().cleanup()


@pytest.mark.outside
async def test_while_hands_is_at_the_phone_the_desk_is_neither_heard_nor_played_to(call: Call, a_transport: tuple[KeyedAudioTransport, Desk]) -> None:
    transport, desk = a_transport
    echo = cast(Output, transport.output().opened).echo  # the canceller the desk streams were attached with
    call.key.move("start", "shortcut")  # a turn opened at the desk takes hands there...
    assert call.key.gate.place == "desk"
    call.page.send("press")  # ...and one opened at the phone takes it back
    await call.until(lambda: call.key.gate.place == "phone")
    transport.input()._captured(echo, b"\x7f\x7f" * 320, 320, None, 0)  # pyright: ignore[reportPrivateUsage]
    await asyncio.sleep(0.05)
    # The page sent no audio, so any frame received would be the desk's.
    assert captured_under(call.drain()) == []
    speech = (np.full(24000 // 25, 6000, dtype=np.int16)).tobytes()
    assert await asyncio.wait_for(transport.output().write_audio_frame(OutputAudioRawFrame(audio=speech, sample_rate=24000, num_channels=1)), 5)
    assert desk.written == []
    await call.until(lambda: any(np.abs(frame.to_ndarray()).max() > 1000 for frame in call.page.played))


@pytest.mark.outside
async def test_a_page_that_goes_quiet_is_hung_up_and_hands_is_at_the_desk_again(call: Call, monkeypatch: pytest.MonkeyPatch) -> None:
    # A browser closed outright says nothing; its microphone simply stops arriving.
    monkeypatch.setattr(phone_module, "QUIET_SECS", 0.2)
    call.page.send(LOUD)
    await call.until(lambda: call.key.gate.place == "desk")
    [event] = calls(call.recorded)
    assert left(event).reason == "went quiet"


async def nobody_types(text: str) -> None:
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
    """Once the page waits to ask Tailscale again at `due`; said with every wait it began, if it never does."""
    try:
        async with asyncio.timeout(5):
            await clock.sleeping(due)
    except TimeoutError:
        raise AssertionError(f"Tailscale was not to be asked again at {due}s: the waits begun were {clock.begun}") from None


async def _served(home: Home, answers: list[Tailnet | Untailed], waits: list[float], monkeypatch: pytest.MonkeyPatch) -> tuple[list[Entry], dict[str | None, bytes]]:
    """What serving the page records, on a loopback port the system picks, while Tailscale answers `answers`: the first
    as the page comes up and one each renewal after it, each renewal `waits` seconds after the ask before it, the page
    served from inside a unit of work of its own; and the certificate then shown to a phone asking for TAILNET, and for
    no name."""
    clock = VirtualClock()
    asking = iter(answers)

    async def asked() -> Tailnet | Untailed:
        return next(asking)

    monkeypatch.setattr(phonepage, "PHONE_HOST", "127.0.0.1")
    monkeypatch.setattr(phonepage, "PHONE_PORT", 0)
    recorded: list[Entry] = []
    phone = Phone(SYSTEM, PushToTalk(SYSTEM, lambda _: None), heard_rate=16000, played_rate=24000, record=recorded.append, speaking=lambda: False)
    pages = phone_pages(SYSTEM, FakeChildren(SYSTEM), phone, IdleBrain(), nobody_types, SummaryStore(Summaries(home.summaries)), home.audit, phone_key(SYSTEM, home), recorded.append, {}, unused_gallery(), *unused_wake(home))
    with unit("hands.start", recorded.append, begun(clock)):
        serving = asyncio.create_task(phonepage.serve_phone(clock, pages, home, asked, recorded.append))
    async with asyncio.timeout(5):
        while not events(recorded, "phone.served"):
            await asyncio.sleep(0.01)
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
    renewed = events(recorded, "phone.renewed")
    # Each renewal is the root of a trace of its own, whatever was open where the page was served.
    assert len(renewed) == len(answers) - 1 and all(event.parent_id is None for event in renewed) and len({event.trace_id for event in renewed}) == len(renewed)
    return recorded, shown


DAY = 24 * 60 * 60.0


@pytest.mark.outside
async def test_the_page_served_under_the_tailnet_name_is_one_event_naming_it_and_when_its_certificate_ends(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = Home(tmp_path)
    issued = own_certificate(SYSTEM, Home(tmp_path / "issued"))
    recorded, shown = await _served(home, [_tailnet(issued)], [DAY], monkeypatch)
    [event] = events(recorded, "phone.served")
    assert event.outcome == "ok"
    # The port the system bound, not the 0 it was asked for; and the end of the certificate a phone is shown.
    port = event.facts["port"]
    ends = x509.load_der_x509_certificate(shown[TAILNET]).not_valid_after_utc
    assert dict(event.facts) == {"port": port, "tailnet": TAILNET, "tailnet_not_after": ends, "asked_again_in": datetime.timedelta(days=1)} and isinstance(port, int) and port > 0
    assert shown == {TAILNET: _der(issued), None: _der((home.phone / "own.crt", home.phone / "own.key"))}


@pytest.mark.outside
async def test_each_renewal_of_the_tailnet_certificate_is_one_event_and_one_tailscale_refuses_keeps_the_chain_served(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    first, renewed = (own_certificate(SYSTEM, Home(tmp_path / name)) for name in ("first", "renewed"))
    recorded, shown = await _served(Home(tmp_path), [_tailnet(first), _tailnet(renewed), Untailed("tailscale cert failed (1): rate limited")], [DAY, DAY, DAY], monkeypatch)
    ok, failed = events(recorded, "phone.renewed")
    served = {"tailnet": TAILNET, "tailnet_not_after": x509.load_der_x509_certificate(shown[TAILNET]).not_valid_after_utc, "asked_again_in": datetime.timedelta(days=1)}
    assert (ok.outcome, dict(ok.facts)) == ("ok", served)
    # The refusal says why, and names the chain still served, and when it ends: it is asked again a day on, as ever.
    assert (failed.outcome, failed.error, dict(failed.facts)) == ("failed", "tailscale cert failed (1): rate limited", served)
    assert shown[TAILNET] == _der(renewed)


@pytest.mark.outside
async def test_a_page_tailscale_refused_at_the_start_is_served_under_the_tailnet_name_within_a_minute_of_it_giving_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    issued = own_certificate(SYSTEM, Home(tmp_path / "issued"))
    refused = "Tailscale is not connected to the tailnet: its state is Starting"
    recorded, shown = await _served(Home(tmp_path), [Untailed(refused), _tailnet(issued)], [60.0, DAY], monkeypatch)
    [served] = events(recorded, "phone.served")
    port = served.facts["port"]
    assert (served.outcome, served.error, dict(served.facts)) == ("failed", refused, {"port": port, "asked_again_in": datetime.timedelta(minutes=1)})
    [renewed] = events(recorded, "phone.renewed")
    assert (renewed.outcome, dict(renewed.facts)) == ("ok", {"tailnet": TAILNET, "tailnet_not_after": not_after(issued[0].read_bytes()), "asked_again_in": datetime.timedelta(days=1)})
    assert shown[TAILNET] == _der(issued)


@pytest.mark.outside
async def test_a_tailscale_that_goes_on_refusing_is_asked_again_ever_less_often_down_to_once_a_day(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A machine whose Tailscale is never there: each ask fails its event, and the asks back off to the daily renewal.
    waits = [60.0, 120.0, 240.0, 480.0, 960.0, 1920.0, 3840.0, 7680.0, 15360.0, 30720.0, 61440.0, DAY, DAY]
    recorded, shown = await _served(Home(tmp_path), [Untailed("the tailscale command is not on the PATH")] * len(waits), waits, monkeypatch)
    asked = events(recorded, "phone.served") + events(recorded, "phone.renewed")
    assert [(event.outcome, event.error) for event in asked] == [("failed", "the tailscale command is not on the PATH")] * len(waits)
    assert [event.facts["asked_again_in"] for event in asked] == [datetime.timedelta(seconds=wait) for wait in waits]
    assert shown[TAILNET] == shown[None]


@pytest.mark.outside
async def test_a_call_to_the_served_page_is_the_root_of_a_trace_of_its_own_and_the_brain_conversation_and_backlog_are_served_beside_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The page's requests run in a context copied inside `phone.served`, which ended as the page came up.
    async def asked() -> Untailed:
        return Untailed("the tailscale command is not on the PATH")

    monkeypatch.setattr(phonepage, "PHONE_HOST", "127.0.0.1")
    monkeypatch.setattr(phonepage, "PHONE_PORT", 0)
    recorded: list[Entry] = []
    phone = Phone(SYSTEM, PushToTalk(SYSTEM, lambda _: None), heard_rate=16000, played_rate=24000, record=recorded.append, speaking=lambda: False)
    typed: list[str] = []

    async def typing(text: str) -> None:
        typed.append(text)

    home = Home(tmp_path)
    key = phone_key(SYSTEM, home)
    serving = asyncio.create_task(phonepage.serve_phone(SYSTEM, phone_pages(SYSTEM, FakeChildren(SYSTEM), phone, IdleBrain(), typing, SummaryStore(Summaries(home.summaries)), home.audit, key, recorded.append, {}, unused_gallery(), *unused_wake(home)), home, asked, recorded.append))
    async with asyncio.timeout(5):
        while not recorded:
            await asyncio.sleep(0.01)
    [served] = recorded
    assert isinstance(served, WideEvent)
    unverified = ssl.create_default_context()
    unverified.check_hostname, unverified.verify_mode = False, ssl.CERT_NONE
    async with ClientSession() as session, session.post(f"https://127.0.0.1:{served.facts['port']}/offer", data="{}", ssl=unverified) as refused:
        assert refused.status == 401
    # The gallery is mounted on the phone's server: its read is refused for want of the key, not unrouted.
    async with ClientSession() as session, session.get(f"https://127.0.0.1:{served.facts['port']}/gallery/state", ssl=unverified) as gallery:
        assert gallery.status == 401
    [event] = calls(recorded)
    assert event.parent_id is None and event.trace_id != served.trace_id
    keyed = {"Authorization": bearer(key)}
    async with ClientSession() as session, session.post(f"https://127.0.0.1:{served.facts['port']}/conversation/typed", json={"text": "hello"}, headers=keyed, ssl=unverified) as sent:
        assert sent.status == 202
    assert typed == ["hello"]
    async with ClientSession() as session, session.get(f"https://127.0.0.1:{served.facts['port']}/backlog/tickets", headers=keyed, ssl=unverified) as unnamed:
        assert unnamed.status == 400 and "project" in await unnamed.text()
    async with ClientSession() as session, session.get(f"https://127.0.0.1:{served.facts['port']}/brain", headers=keyed, ssl=unverified) as read:
        assert read.status == 200 and (await read.json())["shown"] == {"doing": "idle", "calls": []}
    # Nothing on the page reaches a working session.
    async with ClientSession() as session, session.post(f"https://127.0.0.1:{served.facts['port']}/sessions/s1/interrupt", headers=keyed, ssl=unverified) as gone:
        assert gone.status == 404
    serving.cancel()
    with pytest.raises(asyncio.CancelledError):
        await serving
    await phone.stop()


@pytest.mark.outside
async def test_a_read_the_page_leaves_waiting_at_hands_ends_there_saying_the_page_left_and_no_long_poll_goes_on_for_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def asked() -> Untailed:
        return Untailed("the tailscale command is not on the PATH")

    monkeypatch.setattr(phonepage, "PHONE_HOST", "127.0.0.1")
    monkeypatch.setattr(phonepage, "PHONE_PORT", 0)
    recorded: list[Entry] = []
    phone = Phone(SYSTEM, PushToTalk(SYSTEM, lambda _: None), heard_rate=16000, played_rate=24000, record=recorded.append, speaking=lambda: False)
    home = Home(tmp_path)
    key = phone_key(SYSTEM, home)
    brain = IdleBrain()
    serving = asyncio.create_task(phonepage.serve_phone(SYSTEM, phone_pages(SYSTEM, FakeChildren(SYSTEM), phone, brain, nobody_types, SummaryStore(Summaries(home.summaries)), home.audit, key, recorded.append, {}, unused_gallery(), *unused_wake(home)), home, asked, recorded.append))
    await patiently(lambda: events(recorded, "phone.served") != [], lambda: len(recorded))
    [served] = events(recorded, "phone.served")
    unverified = ssl.create_default_context()
    unverified.check_hostname, unverified.verify_mode = False, ssl.CERT_NONE
    keyed = {"Authorization": bearer(key)}
    address = f"https://127.0.0.1:{served.facts['port']}/brain"
    async with ClientSession() as session:
        async with session.get(address, headers=keyed, ssl=unverified) as first:
            seen = (await first.json())["seen"]
        async def second() -> None:
            async with session.get(f"{address}?seen={seen}", headers=keyed, ssl=unverified) as read:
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
    assert isinstance(waited, float) and waited < 5_000
    assert (answered.facts["page_left"], left.facts["page_left"]) == (False, True)
    serving.cancel()
    with pytest.raises(asyncio.CancelledError):
        await serving
    await phone.stop()


@pytest.mark.outside
async def test_a_deed_whose_phone_goes_away_before_it_is_answered_runs_to_its_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def asked() -> Untailed:
        return Untailed("the tailscale command is not on the PATH")

    monkeypatch.setattr(phonepage, "PHONE_HOST", "127.0.0.1")
    monkeypatch.setattr(phonepage, "PHONE_PORT", 0)
    recorded: list[Entry] = []
    phone = Phone(SYSTEM, PushToTalk(SYSTEM, lambda _: None), heard_rate=16000, played_rate=24000, record=recorded.append, speaking=lambda: False)
    typed: list[str] = []
    typing_begun, typing_may_end = asyncio.Event(), asyncio.Event()

    async def typing(text: str) -> None:
        typing_begun.set()
        await typing_may_end.wait()
        typed.append(text)

    home = Home(tmp_path)
    key = phone_key(SYSTEM, home)
    serving = asyncio.create_task(phonepage.serve_phone(SYSTEM, phone_pages(SYSTEM, FakeChildren(SYSTEM), phone, IdleBrain(), typing, SummaryStore(Summaries(home.summaries)), home.audit, key, recorded.append, {}, unused_gallery(), *unused_wake(home)), home, asked, recorded.append))
    await patiently(lambda: events(recorded, "phone.served") != [], lambda: len(recorded))
    [served] = events(recorded, "phone.served")
    unverified = ssl.create_default_context()
    unverified.check_hostname, unverified.verify_mode = False, ssl.CERT_NONE
    async with ClientSession() as session:
        async def sending() -> None:
            async with session.post(f"https://127.0.0.1:{served.facts['port']}/conversation/typed", json={"text": "hello"}, headers={"Authorization": bearer(key)}, ssl=unverified):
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


def test_the_phone_key_is_made_once_readable_by_the_user_alone(tmp_path: Path) -> None:
    home = Home(tmp_path)
    key = phone_key(SYSTEM, home)
    assert key and phone_key(SYSTEM, home) == key
    assert (home.phone / "key").stat().st_mode & 0o777 == 0o600
    # Nothing is left beside it from its making.
    assert [path.name for path in home.phone.iterdir()] == ["key"]


def test_a_key_file_that_holds_no_key_lets_no_call_in(tmp_path: Path) -> None:
    home = Home(tmp_path)
    home.phone.mkdir(parents=True)
    (home.phone / "key").write_text("\n")
    with pytest.raises(Rejected, match="holds no key"):
        phone_key(SYSTEM, home)


def test_hands_own_certificate_is_kept_until_near_its_end_and_made_again_then(tmp_path: Path) -> None:
    home = Home(tmp_path)
    made = datetime.datetime(2026, 10, 3, tzinfo=datetime.UTC)
    cert, key = own_certificate(VirtualClock(made), home)
    first = cert.read_bytes()
    assert own_certificate(VirtualClock(made + datetime.timedelta(days=300)), home) == (cert, key) and cert.read_bytes() == first
    own_certificate(VirtualClock(made + datetime.timedelta(days=397 - RENEW_DAYS + 1)), home)
    assert cert.read_bytes() != first
    # The certificate and its key are a pair a server loads.
    server_context(cert, key)
    assert key.stat().st_mode & 0o777 == 0o600
