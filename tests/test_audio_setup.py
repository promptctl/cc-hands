"""Drive the same guide, gesture, PCM callbacks and drained playback as the app, without personal access."""

import asyncio
import threading
from collections.abc import Callable, Coroutine, Generator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import cast, override

import pytest
from fakechildren import FakeChildren, exited

from hands.client.media import Devices, Stream
from hands.clock import Clock
from hands.daemon import audiosetup, cli, desktop, loopback
from hands.daemon.audiosetup import Authorization, Permissions, Setup
from hands.daemon.guidance import Page
from hands.daemon.loopback import Operation, Retry, Route, Trial, supervised
from hands.sessions import wide
from hands.threads import off_loop
from hands.virtualclock import VirtualClock
from hands.voice import talkkey
from hands.voice.devicechoice import Choices, DefaultDevices, Endpoint, Hardware, Named
from hands.voice.pushtotalk import KeyEvent, OtherInput, Pressed, Released

OPEN = "/usr/bin/open"
ROUTE = Route(Endpoint(4, "Fixture microphone", None), Endpoint(8, "Private output", 123))
PHRASE = b"\x10\x22\x33\x44" * 160


def click(page: Page, button: str) -> Page:
    if page.alternative and button == page.alternative[0]:
        return page.alternative[1]()
    assert page.action == button, page
    assert page.advance
    return page.advance()


class Ticking(VirtualClock):
    @override
    def sleep(self, seconds: float) -> asyncio.Future[None]:
        wait = super().sleep(seconds)
        _ = asyncio.get_running_loop().call_soon(self.advance, seconds)
        return wait


class Port:
    def __init__(self, live: bool, closing: Callable[[], None] = lambda: None) -> None:
        self.closing = closing
        self.live = live
        self.closed = False

    def close(self) -> None:
        assert not self.closed
        self.closing()
        self.closed = True

    def is_active(self) -> bool:
        return self.live


type Capture = Callable[[bytes, int, object, int], tuple[None, int]]
type Play = Callable[[None, int, object, int], tuple[bytes, int]]


class Desk:
    def __init__(self, account: Path, fault: str = "") -> None:
        self.clock = Ticking()
        self.children = FakeChildren(self.clock, {OPEN: exited(0)})
        self.home = desktop.application_home(account)
        self.locks = account / "desk"
        self.permissions: list[str] = []
        self.microphone = Authorization.AUTHORIZED
        self.keyboard = True
        self.route = ROUTE
        self.attempts = 0
        self.sent: list[bytes] = []
        self.phrase = PHRASE
        self.complete = 0
        self.events: list[wide.WideEvent] = []
        self.fault = fault
        self.before_take: Callable[[], None] = lambda: None
        self.input_close: Callable[[], None] = lambda: None
        self.ports: list[Port] = []
        self.listening = False
        self.watching = False
        self.terminated = False
        self.key: Callable[[KeyEvent], None] | None = None
        self.changed: Callable[[], None] | None = None
        self.lost: Callable[[], None] | None = None
        self.capture: Capture | None = None

    def grant(self, name: str) -> None:
        self.permissions.append(name)
        if name == "mic":
            self.microphone = Authorization.DENIED if self.fault == "refuse" else Authorization.AUTHORIZED
        else:
            self.keyboard = self.fault != "refuse"

    def proceed(self) -> Page:
        with cli.during_setup(self.clock, self.home, self.events.append) as owner:
            assert not owner
        self.complete += 1
        return Page("Finished", "Confirmed", "Done")

    def current(self) -> Route:
        mic = 0 if self.fault == "missing" else self.route.microphone.device
        hardware = Hardware(DefaultDevices(mic, self.route.speaker.device))
        return loopback.selected(
            Choices(),
            hardware,
            lambda _, output: self.route.speaker if output else self.route.microphone,
            lambda _: self.fault == "mute",
        )

    def setup(self) -> Setup:
        trial = Trial(self.clock, self.current, self.devices, self.progress, self.tap, self.watch)
        access = Permissions(
            lambda: self.microphone, lambda: self.grant("mic"), lambda: self.keyboard, lambda: self.grant("key")
        )
        return Setup(
            self.home,
            self.home.root / "resume",
            self.locks,
            self.children,
            self.events.append,
            access,
            self.current,
            trial.check,
            lambda: Page("Review", "", "Continue"),
            self.proceed,
        )

    def devices(self, route: Route, active: Callable[[], bool]) -> Devices:
        self.attempts += 1
        self.terminated = False
        return audiosetup.devices(self.clock, route, active, lambda: self)

    def get_device_count(self) -> int:
        return 2

    def get_device_info_by_index(self, device_index: int) -> object:
        return (self.get_default_output_device_info(), self.get_default_input_device_info())[device_index]

    def get_default_input_device_info(self) -> object:
        return {"name": self.route.microphone.name, "maxInputChannels": 1, "maxOutputChannels": 0}

    def get_default_output_device_info(self) -> object:
        return {"name": self.route.speaker.name, "maxOutputChannels": 2, "maxInputChannels": 0}

    def tap(self, clock: Clock, heard: Callable[[KeyEvent], None], lost: Callable[[], None]) -> Callable[[], None]:
        assert not self.listening
        self.listening = True
        self.key, self.lost = heard, lost
        if self.fault == "modified":
            heard(OtherInput(shift_chord=True))
            heard(Released())
        elif self.fault != "no key":
            heard(Pressed(clock.now()))
            heard(OtherInput())
            heard(Released())
            if self.fault != "shortcut":
                heard(Pressed(clock.now()))

        def stop() -> None:
            self.listening = False

        return stop

    @contextmanager
    def watch(self, changed: Callable[[], None]) -> Generator[None]:
        self.changed = changed
        self.watching = True
        try:
            yield
        finally:
            self.watching = False

    def open(self, **settings: object) -> Stream:
        assert self.watching
        assert not self.terminated
        if settings.get("input"):
            assert settings["input_device_index"] == 1
            if self.fault == "slow open":
                self.clock.advance(2)
            self.capture = cast(Capture, settings["stream_callback"])
            port = Port(True, self.input_close)
        else:
            assert self.ports[-1].closed
            assert not self.listening
            assert settings["output_device_index"] == 0
            take = cast(Play, settings["stream_callback"])
            self.before_take()
            samples, _ = take(None, 160, None, 0)
            if self.fault != "partial":
                samples += take(None, 160, None, 4 if self.fault == "underflow" else 0)[0]
            self.sent.append(samples)
            port = Port(self.fault in {"no drain", "close playback"})
        self.ports.append(port)
        return port

    def terminate(self) -> None:
        assert all(port.closed for port in self.ports)
        self.terminated = True

    def progress(self, title: str, _detail: str) -> bool:
        if title.startswith("Playing") and self.fault == "close playback" and self.sent:
            return False
        if "Speak now" not in title or not title.startswith("🎙"):
            return True
        assert self.key
        assert self.lost
        assert self.changed
        assert self.capture
        assert self.listening
        if self.fault == "close":
            return False
        if self.fault == "stall":
            return True
        phrase = bytes(640) if self.fault == "silence" else self.phrase
        _ = self.capture(phrase, 320, None, 2 if self.fault == "overflow" else 0)
        if self.fault == "lost":
            self.lost()
        if self.fault == "unplug":
            self.changed()
        if self.fault == "stuck":
            return True
        if self.fault == "second press":
            self.key(Pressed(self.clock.now()))
        self.key(Released())
        _ = self.capture(b"\x01\x77" * 320, 320, None, 0)
        return True

    @contextmanager
    def audio_claim(self, root: Path) -> Generator[bool]:
        with cli.during_setup(self.clock, talkkey.DeskAudio(root), self.events.append) as owner:
            yield owner is None

    def released(self) -> None:
        assert self.terminated
        assert not self.listening
        assert not self.watching
        with talkkey.ownership(self.locks) as key, self.audio_claim(self.locks) as audio:
            assert key
            assert audio


def test_decline_each_permission_retry_from_settings_and_record_only_after_both(tmp_path: Path) -> None:
    desk = Desk(tmp_path, "refuse")
    desk.microphone = Authorization.UNDETERMINED
    desk.keyboard = False
    first = desk.setup().begin()
    assert "memory" in first.detail
    assert not desk.permissions
    denied = click(first, "Request Microphone")
    assert desk.permissions == ["mic"]
    assert desk.attempts == 0
    settings = click(denied, "Open Settings")
    assert desk.children.asked[-1].argv == (
        OPEN,
        "x-apple.systempreferences:com.apple.settings.PrivacySecurity.extension?Privacy_Microphone",
    )
    desk.microphone = Authorization.AUTHORIZED
    key = click(settings, "Check again")
    assert "keystrokes" in key.detail
    denied = click(key, "Request Input Monitoring")
    assert desk.permissions == ["mic", "key"]
    assert desk.attempts == 0
    _ = click(denied, "Open Settings")
    assert desk.children.asked[-1].argv == (
        OPEN,
        "x-apple.systempreferences:com.apple.settings.PrivacySecurity.extension?Privacy_ListenEvent",
    )
    desk.keyboard = True
    reopened = click(desk.setup().resume(), "Continue")
    assert "Fixture microphone" in reopened.detail
    assert "Private output" in reopened.detail
    assert "discards the recording" in reopened.detail
    assert "Claude receives the words" in reopened.detail
    assert str(desk.home.root) in reopened.detail
    assert "audit/app" in reopened.detail
    assert "clips/app" in reopened.detail
    assert desk.attempts == desk.complete == 0
    _ = click(reopened, "Sound settings")
    assert desk.children.asked[-1].argv == (OPEN, "x-apple.systempreferences:com.apple.Sound-Settings.extension")


def test_every_recording_is_fresh_and_needs_its_own_positive_confirmation(tmp_path: Path) -> None:
    desk = Desk(tmp_path)
    desk.microphone = Authorization.UNDETERMINED
    desk.keyboard = False
    key = click(desk.setup().begin(), "Request Microphone")
    ready = click(key, "Request Input Monitoring")
    assert desk.permissions == ["mic", "key"]
    heard = click(ready, "Start check")
    desk.released()
    assert heard.title == "Did you hear yourself?"
    assert heard.action == "Try again"
    assert desk.sent == [PHRASE]
    assert not desk.complete
    desk.phrase = b"\x22\x33" * 320
    heard = click(click(heard, "Try again"), "Start check")
    assert desk.sent == [PHRASE, desk.phrase]
    assert not desk.complete
    assert click(heard, "I heard myself").title == "Finished"
    assert desk.complete == 1
    assert not desk.children.asked
    assert "Private output" not in repr(desk.events)
    assert repr(PHRASE[:10]) not in repr(desk.events)


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("silence", "sound"),
        ("overflow", "microphone"),
        ("stall", "microphone"),
        ("lost", "key"),
        ("second press", "release"),
        ("unplug", "changed"),
        ("close", "paused"),
        ("stuck", "eight"),
        ("no key", "hold"),
        ("shortcut", "shortcut"),
        ("modified", "shortcut"),
        ("underflow", "Playback"),
        ("partial", "Playback"),
        ("no drain", "Playback"),
        ("close playback", "paused"),
    ],
)
def test_interruptions_never_offer_a_confirmation_and_release_the_devices(
    tmp_path: Path, fault: str, reason: str
) -> None:
    desk = Desk(tmp_path, fault)
    result = click(desk.setup().begin(), "Start check")
    assert result.title == "Voice check incomplete", result
    assert reason in result.detail, result
    assert not desk.complete
    if fault not in {"underflow", "partial", "no drain", "close playback"}:
        assert not desk.sent
    desk.released()
    desk.fault = ""
    assert click(result, "Try again").action == "Start check"


@pytest.mark.parametrize("resource", ["audio", "right Shift"])
def test_another_hands_owner_keeps_its_claim_and_blocks_recording(tmp_path: Path, resource: str) -> None:
    desk = Desk(tmp_path)
    owner = talkkey.ownership if resource == "right Shift" else desk.audio_claim
    with owner(desk.locks) as owns:
        assert owns
        refused = click(desk.setup().begin(), "Start check")
        assert resource in refused.detail
        assert not desk.attempts
        with owner(desk.locks) as taken:
            assert not taken
    assert click(click(refused, "Try again"), "Start check").title == "Did you hear yourself?"


@pytest.mark.parametrize("fault", ["missing", "mute"])
def test_check_the_selected_devices_at_start_and_confirmation(tmp_path: Path, fault: str) -> None:
    desk = Desk(tmp_path, fault)
    retry = desk.setup().begin()
    assert retry.action == "Try again"
    assert ("microphone" if fault == "missing" else "Unmute") in retry.detail
    desk.fault = ""
    old = click(retry, "Try again")
    desk.route = replace(ROUTE, speaker=replace(ROUTE.speaker, source=456))
    changed = click(old, "Start check")
    assert "changed" in changed.detail
    assert desk.attempts == 0
    confirm = click(click(changed, "Try again"), "Start check")
    desk.route = ROUTE
    assert "changed" in click(confirm, "I heard myself").detail
    assert not desk.complete


def test_busy_navigation_retries_the_unfinished_move_before_requesting_access(tmp_path: Path) -> None:
    desk = Desk(tmp_path)
    desk.microphone = Authorization.UNDETERMINED
    setup = desk.setup()
    with cli.during_setup(desk.clock, desk.home, desk.events.append):
        unavailable = setup.begin()
    offer = click(unavailable, "Try again")
    _ = click(offer, "Request Microphone")
    assert setup.checkpoint.read_bytes() == b"voice"
    with cli.during_setup(desk.clock, desk.home, desk.events.append):
        busy = click(setup.resume(), "Review setup")
    assert click(busy, "Try again").title == "Review"
    assert setup.checkpoint.read_bytes() == b""


def test_never_route_private_playback_to_a_default_replacing_the_named_headphones() -> None:
    with pytest.raises(Retry, match="Reconnect the output"):
        _ = loopback.selected(
            Choices(output=Named("Headphones")),
            Hardware(DefaultDevices(4, 8)),
            lambda _, output: ROUTE.speaker if output else ROUTE.microphone,
            lambda _: False,
        )


def test_opening_time_does_not_count_as_a_missing_audio_callback(tmp_path: Path) -> None:
    desk = Desk(tmp_path, "slow open")
    assert click(desk.setup().begin(), "Start check").title == "Did you hear yourself?"
    assert desk.sent == [PHRASE]


def test_device_lost_between_opening_and_first_playback_buffer_gets_no_samples(tmp_path: Path) -> None:
    desk = Desk(tmp_path)

    def unplug() -> None:
        assert desk.changed
        desk.changed()

    desk.before_take = unplug
    page = click(desk.setup().begin(), "Start check")
    assert "changed" in page.detail
    assert desk.sent == [b""]
    desk.released()


def test_output_delayed_beyond_the_clip_deadline_receives_no_samples(tmp_path: Path) -> None:
    desk = Desk(tmp_path)
    desk.before_take = lambda: desk.clock.advance(4)
    page = click(desk.setup().begin(), "Start check")
    assert page.title == "Voice check incomplete"
    assert desk.sent == [b""]
    desk.released()


@pytest.mark.parametrize("interruption", ["Close", "timeout"])
@pytest.mark.parametrize("stalled", ["route", "microphone", "output"])
def test_late_driver_cannot_play_old_audio_when_the_window_returns(
    tmp_path: Path, interruption: str, stalled: str
) -> None:
    work: Coroutine[object, object, None] = late_driver(tmp_path, interruption, stalled)
    asyncio.run(work)


async def late_driver(tmp_path: Path, interruption: str, stalled: str) -> None:
    # Keep the driver inside a route check, input close or output open until the independent supervisor has actually returned.
    desk = Desk(tmp_path)
    clock = VirtualClock()
    opened = threading.Event()
    unblock = threading.Event()
    ended = threading.Event()
    visible = True
    attempts: list[Operation] = []

    def delay() -> None:
        opened.set()
        _ = unblock.wait()

    def route() -> Route:
        if stalled == "route" and desk.capture:
            delay()
        return desk.current()

    def driver(operation: Operation) -> None:
        try:
            attempts.append(operation)
            trial = Trial(desk.clock, route, desk.devices, desk.progress, desk.tap, desk.watch)
            with pytest.raises(Retry):
                trial.check(ROUTE, operation)
        finally:
            ended.set()

    if stalled == "route":
        desk.fault = "stall"
    elif stalled == "microphone":
        desk.input_close = delay
    else:
        desk.before_take = delay
    work: Coroutine[object, object, None] = supervised(clock, lambda: visible, lambda *_: True, driver)
    active = asyncio.create_task(work)
    try:
        assert await off_loop(opened.wait, "driver reached the gate")
        assert desk.listening == (stalled != "output")
        if stalled == "route":
            assert desk.capture
            assert desk.key
            _ = desk.capture(PHRASE, 320, None, 0)
            desk.key(Released())
            _ = desk.capture(b"\x01\x77" * 320, 320, None, 0)
        assert attempts[0].pcm[:] == PHRASE
        visible = interruption != "Close"
        clock.advance(11)
        with pytest.raises(Retry, match="responding" if visible else "paused"):
            await active
        visible = True
        assert not desk.listening
        assert desk.capture
        _ = desk.capture(PHRASE, 320, None, 0)
        assert attempts[0].pcm[:] == b""
    finally:
        unblock.set()
    assert await off_loop(ended.wait, "cleaned up")
    assert desk.sent == ([b""] if stalled == "output" else [])
    desk.released()


def test_preferences_keep_independent_devices_and_a_voice_without_playback(tmp_path: Path) -> None:
    from hands.daemon import config, soundsettings
    from hands.voice import voicechoice
    from hands.voice.devicechoice import Auto, Named

    desk = Desk(tmp_path, "mute")
    home = desk.home
    _ = home.config.write_text("# keep my settings\n[audio]\noutput_device = 'Speakers'\n")
    config.choose_device(home, output=False, name="External mic")
    assert config.load(home).config.devices == Choices(Named("External mic"), Named("Speakers"))
    config.choose_device(home, output=True, name=None)
    assert config.load(home).config.devices == Choices(Named("External mic"), Auto())
    assert "# keep my settings" in home.config.read_text()
    assert soundsettings.endpoint(Named("Speakers"), "Earbuds", ("Earbuds",)).name == "Earbuds"
    voice = voicechoice.Voice("alba")
    _ = soundsettings.choose(home, desk.clock, False, voice)
    assert voicechoice.chosen(desktop.application_home(tmp_path)) == voice
    _ = soundsettings.choose(home, desk.clock, False, voicechoice.DEFAULT)
    assert voicechoice.chosen(home) == voicechoice.DEFAULT
    assert not desk.ports and not desk.permissions


def test_meter_runs_on_request_with_muted_output_and_no_keyboard_then_releases_input(tmp_path: Path) -> None:
    from hands.daemon import soundsettings

    desk = Desk(tmp_path, "mute")
    desk.keyboard = False
    desk.watching = True

    def open_input(name: str, output: bool, active: Callable[[], bool]) -> Devices:
        assert not output
        return soundsettings.device(desk.clock, name, output, active, lambda: desk)

    io = replace(soundsettings.installed(desk.home, desk.clock), open=open_input)
    meter = soundsettings.Check(io, desk.clock)

    def samples() -> None:
        assert desk.capture
        _ = desk.capture(b"\x00\x40" * 320, 320, None, 0)
        assert "▮" in meter.detail
        meter.stopped.set()

    assert not desk.capture
    original = desk.open

    def opened(**settings: object) -> Stream:
        stream = original(**settings)
        samples()
        return stream

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(desk, "open", opened)
        _ = meter.run(desk.route.microphone.name, False, None)
    assert desk.terminated and not desk.sent and not desk.permissions
    assert desk.ports[0].closed


def test_a_preview_cancelled_during_synthesis_cannot_play_after_return(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from hands.client.controller import Audio
    from hands.daemon import soundsettings
    from hands.voice import voicechoice

    desk = Desk(tmp_path)
    entered, release = threading.Event(), threading.Event()
    outputs: list[str] = []

    def render(voice: voicechoice.Voice | None) -> Audio:
        assert voice == "alba"
        entered.set()
        _ = release.wait()
        return Audio(bytes(320), 16000)

    def open_device(name: str, _output: bool, _active: Callable[[], bool]) -> Devices:
        outputs.append(name)
        raise AssertionError(name)

    io = replace(soundsettings.installed(desk.home, desk.clock), open=open_device, render=render)
    with ThreadPoolExecutor(max_workers=1) as work:
        controls = soundsettings.Controls(desk.home, desk.clock, io, work)
        controls.listen("Speaker", True, voicechoice.Voice("alba"))
        try:
            _ = entered.wait()
            controls.stop()
            controls.pick("Voice")
        finally:
            release.set()
        assert controls.job and controls.job.result() == ""
    assert not outputs and voicechoice.chosen(desk.home) == voicechoice.DEFAULT
