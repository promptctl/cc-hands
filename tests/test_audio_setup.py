"""Drive the same guide, gesture, PCM callbacks and drained playback as the app, without personal access."""

import asyncio
import threading
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import cast, override

import pytest
from fakechildren import FakeChildren, exited

from hands.client.media import Devices, Stream
from hands.daemon import desktop
from hands.daemon.audiosetup import Authorization, ITermAutomation, Permissions, Setup
from hands.virtualclock import VirtualClock
from hands.voice.devicechoice import Choices, Named

OPEN = "/usr/bin/open"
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


class Desk:
    def __init__(self, account: Path, fault: str = "") -> None:
        self.clock = Ticking()
        self.children = FakeChildren(self.clock, {OPEN: exited(0)})
        self.home = desktop.application_home(account)
        self.locks = account / "desk"
        self.permissions: list[str] = []
        self.microphone = Authorization.AUTHORIZED
        self.keyboard = True
        self.iterm = ITermAutomation.NOT_RUNNING
        self.attempts = 0
        self.fault = fault
        self.ports: list[Port] = []
        self.watching = False
        self.terminated = False
        self.capture: Capture | None = None

    def grant(self, name: str) -> None:
        self.permissions.append(name)
        if name == "mic":
            self.microphone = Authorization.DENIED if self.fault == "refuse" else Authorization.AUTHORIZED
        else:
            self.keyboard = self.fault != "refuse"

    def setup(self) -> Setup:
        access = Permissions(
            lambda: self.microphone, lambda: self.grant("mic"), lambda: self.keyboard, lambda: self.grant("key"),
            lambda: self.iterm, lambda: self.permissions.append("automation"),
        )
        return Setup(self.children, access)

    def get_device_count(self) -> int:
        return 2

    def get_device_info_by_index(self, device_index: int) -> object:
        return (self.get_default_output_device_info(), self.get_default_input_device_info())[device_index]

    def get_default_input_device_info(self) -> object:
        return {"name": "Fixture microphone", "maxInputChannels": 1, "maxOutputChannels": 0}

    def get_default_output_device_info(self) -> object:
        return {"name": "Private output", "maxOutputChannels": 2, "maxInputChannels": 0}

    def open(self, **settings: object) -> Stream:
        self.attempts += 1
        assert self.watching
        assert not self.terminated
        assert settings.get("input")
        assert settings["input_device_index"] == 1
        self.capture = cast(Capture, settings["stream_callback"])
        port = Port(True)
        self.ports.append(port)
        return port

    def terminate(self) -> None:
        assert all(port.closed for port in self.ports)
        self.terminated = True


def test_preferences_keep_independent_devices_and_a_voice_without_playback(tmp_path: Path) -> None:
    from hands.daemon import config, soundsettings
    from hands.voice import voicechoice
    from hands.voice.devicechoice import Auto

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
    assert not desk.ports
    assert not desk.permissions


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
        _ = meter.run("Fixture microphone", False, None)
    assert desk.terminated
    assert not desk.permissions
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
        assert controls.preview.pending
        assert controls.preview.pending.result() == ""
    assert not outputs
    assert voicechoice.chosen(desk.home) == voicechoice.DEFAULT


async def test_stop_and_deadline_release_a_stalled_preview_without_a_callback() -> None:
    await stalled_preview(cancel=True)
    await stalled_preview(cancel=False)


async def stalled_preview(*, cancel: bool) -> None:
    from hands.client.controller import Audio
    from hands.daemon.soundsettings import Sound

    clock = Ticking()
    port = Port(True)

    class Output:
        def open(self, **_settings: object) -> Stream:
            if cancel:
                _ = asyncio.get_running_loop().call_soon(cancelled.set)
            return port

        def terminate(self) -> None:
            assert port.closed

    cancelled = threading.Event()
    devices: Sound = Devices(clock, hardware=Output(), active=lambda: not cancelled.is_set())

    async def finish(sound: Sound) -> float:
        return await sound.play(Audio(bytes(320), 16000))

    assert await finish(devices) == 0
    assert port.closed
    assert cancelled.is_set() == cancel
    devices.close()
