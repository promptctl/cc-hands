"""Independent device choices, input meter and output samples for Mac Settings."""

import asyncio
import ssl
import threading
from collections.abc import Awaitable, Callable, Coroutine
from concurrent.futures import Executor
from contextlib import AbstractContextManager, closing, nullcontext
from dataclasses import dataclass
from functools import partial
from typing import Protocol, cast

import aiohttp

from hands.client.controller import Audio
from hands.client.media import Devices, Hardware, Playable
from hands.clock import Clock
from hands.core.bearer import bearer
from hands.daemon import cli, config
from hands.daemon.downloads import Inventory
from hands.daemon.operations import Cancellation, Failure, Operation
from hands.daemon.panels import Button, Panel
from hands.sessions.home import Home
from hands.sessions.payload import Rejected
from hands.voice import coreaudio, devicechoice, portaudio, voicechoice
from hands.voice.clips import RATE, dbfs
from hands.voice.phoneaddress import phone_token
from hands.voice.voicechoice import DEFAULT, Voice, spoken


class Sound(Protocol):
    def play(self, audio: Playable) -> Coroutine[object, object, float]: ...
    def record(self, capture: Callable[[bytes], None]) -> AbstractContextManager[Callable[[], None]]: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class Endpoint:
    name: str | None
    description: str
    available: tuple[str, ...]


@dataclass(frozen=True)
class System:
    microphone: Endpoint
    speaker: Endpoint
    muted: bool


def endpoint(choice: devicechoice.Choice, default: str | None, devices: tuple[str, ...]) -> Endpoint:
    match choice:
        case devicechoice.Named(name) if name in devices:
            return Endpoint(name, name, devices)
        case devicechoice.Off():
            return Endpoint(None, "Off", devices)
        case devicechoice.Named(name):
            label = f"{name} unavailable · using "
        case devicechoice.Auto():
            label = "System default · "
    return Endpoint(default, label + (default or "No device"), devices)


def system(home: Home, open_audio: Callable[[], portaudio.Lists] = cli.open_portaudio) -> System:
    choices = config.load(home).config.devices
    audio = open_audio()
    try:
        mic = endpoint(choices.input, portaudio.default_input(audio),
                       tuple(item.name for item in portaudio.listing(audio, "maxInputChannels", None)))
        speaker = endpoint(choices.output, portaudio.default_output(audio),
                           tuple(item.name for item in portaudio.listing(audio, "maxOutputChannels", None)))
    finally:
        audio.terminate()
    output = devicechoice.placed(choices, coreaudio.hardware()).output
    quiet = not isinstance(output, devicechoice.Closed) and bool(output.device) and coreaudio.muted(output.device)
    return System(mic, speaker, quiet)


def device(clock: Clock, name: str, output: bool, active: Callable[[], bool],
           open_audio: Callable[[], portaudio.Lists] = cli.open_portaudio) -> Devices:
    audio = open_audio()
    try:
        index = portaudio.device_index(audio, name, "maxOutputChannels" if output else "maxInputChannels")
        if index is None:
            raise OSError(f"{name} disconnected. Choose a connected device.")
        return Devices(clock, cast(Hardware, audio), microphone=None if output else index,
                       speaker=index if output else None, active=active)
    except BaseException:
        audio.terminate()
        raise


def sample(voice: Voice | None) -> Audio:
    if voice is None:
        from hands.voice.cues import WAKE_WORD, sound

        return Audio(sound(WAKE_WORD, RATE, 1), RATE)
    from hands.client.speech import synthesizer

    say = synthesizer(voice)
    return say(f"Hi, I’m {spoken(voice)}. What would you like to work on?")


async def live_choice(home: Home, token: str, voice: Voice, port: int) -> None:
    # [LAW:single-enforcer] The running chooser serializes changes with spoken and phone choices.
    context = ssl.create_default_context(cafile=home.phone / "own.crt")
    async with (
        aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15)) as client,
        client.post(f"https://127.0.0.1:{port}/gallery/use", ssl=context,
                    headers={"Authorization": bearer(token)}, json={"voice": voice}, allow_redirects=False) as reply,
    ):
        if reply.status != 200:
            raise OSError("Hands couldn’t switch voices. Check Downloads and try again.")


def choose(home: Home, clock: Clock, running: bool, voice: Voice, stop: Cancellation | None = None) -> str:
    if running:
        def request() -> Awaitable[None]:
            return live_choice(home, phone_token(clock, home), voice, home.phone_port)

        (stop or Cancellation()).run(request)
    else:
        with voicechoice.voice_files(home):
            voicechoice.keep(home, voice)
    return f"Hands will speak in {spoken(voice)}."


@dataclass(frozen=True)
class AudioIO:
    scan: Callable[[], System]
    open: Callable[[str, bool, Callable[[], bool]], Sound]
    render: Callable[[Voice | None], Audio]
    select: Callable[[bool, Voice, Cancellation], str]


def installed(home: Home, clock: Clock) -> AudioIO:
    return AudioIO(partial(system, home), partial(device, clock), sample, partial(choose, home, clock))


class Check:
    """[LAW:no-ambient-temporal-coupling] Closing one preview cannot enable its output on a later visit."""

    def __init__(self, io: AudioIO, clock: Clock) -> None:
        self.io = io
        self.clock = clock
        self.stopped = threading.Event()
        self.title = "Preparing audio…"
        self.detail = ""

    def active(self) -> bool:
        return not self.stopped.is_set()

    def level(self, frame: bytes) -> None:
        # No recording is kept. Only this buffer's input level crosses into the view.
        level = dbfs(frame)
        bars = 0 if level is None else min(16, max(1, round((level + 60) / 4)))
        self.detail = "▮" * bars + "·" * (16 - bars) + ("  Silence" if level is None else f"  {level:.0f} dB")

    def run(self, name: str, output: bool, voice: Voice | None) -> str:
        async def meter() -> str:
            self.title = f"Input level · {name}"
            with closing(self.io.open(name, False, self.active)) as audio, audio.record(self.level) as healthy:
                while self.active():
                    healthy()
                    await self.clock.sleep(0.05)
            return "Microphone check stopped."

        if not output:
            task: Coroutine[object, object, str] = meter()
            return asyncio.run(task)
        self.title = f"Preparing {spoken(voice)}…" if voice else "Speaker check"
        clip = self.io.render(voice)
        if not self.active():
            return ""
        self.title = f"Playing on {name}"
        with closing(self.io.open(name, True, self.active)) as audio:
            played = asyncio.run(audio.play(clip))
        if not self.active():
            return ""
        return "Playback finished." if played else "Playback stopped. Check your output device."


class Controls:
    def __init__(self, home: Home, clock: Clock, io: AudioIO, worker: Executor) -> None:
        self.home = home
        self.clock = clock
        self.io = io
        self.devices: System | None = None
        self.scan = Operation[System](worker)
        self.rescan = False
        self.preview = Operation[str](worker)
        self.selection = Operation[str](worker)
        self.check: Check | None = None
        self.shutdown = Cancellation()
        self.message = ""
        self.picker = ""
        self.preference: voicechoice.Chosen | None = None
        self.refresh()

    def refresh(self) -> None:
        try:
            self.preference = voicechoice.chosen(self.home)
        except (Rejected, OSError):
            self.preference = None

    @property
    def choosing(self) -> bool:
        return self.selection.busy

    def inspect(self) -> None:
        if self.scan.busy:
            self.rescan = True
        elif not self.check:
            self.scan.begin(self.io.scan)

    def stop(self) -> None:
        if self.check:
            self.check.stopped.set()

    def close(self) -> None:
        self.stop()
        self.shutdown.stop()

    def collect(self) -> None:
        devices = self.scan.take()
        if devices:
            if self.rescan:
                self.rescan = False
                self.inspect()
            elif isinstance(devices, Failure):
                self.devices = None
                self.message = f"Couldn’t list audio devices. {devices.message}"
            else:
                self.devices = devices
        preview = self.preview.take()
        if preview is not None:
            self.check = None
            self.message = f"Couldn’t finish. {preview.message}" if isinstance(preview, Failure) else preview
            self.inspect()
        selection = self.selection.take()
        if selection is not None:
            self.message = f"Couldn’t finish. {selection.message}" if isinstance(selection, Failure) else selection
            self.refresh()

    def pick(self, picker: str) -> None:
        self.picker = picker
        self.message = ""

    def change(self, output: bool, name: str | None) -> None:
        config.choose_device(self.home, output=output, name=name)
        self.pick("")
        self.inspect()

    def listen(self, name: str, output: bool, voice: Voice | None = None) -> None:
        check = Check(self.io, self.clock)
        def play() -> str:
            with voicechoice.voice_files(self.home) if voice else nullcontext():
                return check.run(name, output, voice)

        self.preview.begin(play)
        self.check = check

    def use(self, running: bool, voice: Voice) -> None:
        self.pick("")
        self.selection.begin(partial(self.io.select, running, voice, self.shutdown))

    def panel(self, access: Panel, mic: bool, files: Inventory, running: bool, downloads: Button) -> Panel:
        hardware = self.devices
        if self.check:
            return Panel(self.check.title, self.check.detail, (Button(("stop-audio-check", self.check), "Stop", self.stop),))
        if self.choosing:
            return Panel("Changing voice", "The next reply will use your choice.")
        back = Button("close-audio-picker", "Audio", partial(self.pick, ""))
        if hardware and self.picker in ("Output", "Microphone"):
            output = self.picker == "Output"
            endpoint = hardware.speaker if output else hardware.microphone
            choices = (Button(("select-device", output, None), "System default", partial(self.change, output, None)), *(
                Button(("select-device", output, name), name, partial(self.change, output, name)) for name in endpoint.available
            ))
            return Panel(self.picker, f"Using {endpoint.description}. Changing a device restarts voice.", (back, *choices))
        available = (DEFAULT, *(name for name, _, kept in files.extras if kept))
        chosen = self.preference
        if chosen is None:
            voice = "Choose a voice to replace the unreadable preference."
        else:
            voice = spoken(chosen)
            if chosen not in available:
                voice += f" is unavailable. Hands uses {spoken(DEFAULT)}. Check Downloads."
        speaker = hardware.speaker.name if hardware else None
        if self.picker == "Voice":
            choices = [back, downloads]
            for name in available:
                label = spoken(name) + (" (default)" if name == DEFAULT else "")
                if speaker and files.can_speak:
                    choices.append(Button(("preview-voice", speaker, name), f"Preview {label}",
                                          partial(self.listen, speaker, True, name)))
                # Reinstalling an optional voice restores its files while the live service keeps its fallback.
                if running or name != chosen:
                    choices.append(Button(("select-voice", running, name), f"Use {label}", partial(self.use, running, name)))
            return Panel("Speaking voice", f"Preference · {voice}\n{self.message}", tuple(choices))
        details = [self.message, f"Speaking voice · {voice}", access.title, access.detail]
        buttons = list(access.buttons)
        if hardware:
            details[1:1] = [f"Input · {hardware.microphone.description}", f"Output · {hardware.speaker.description}"]
            if hardware.muted:
                details.insert(0, "Your output is muted. Raise the volume to hear replies.")
            if hardware.microphone.name and mic:
                buttons.append(Button(("input-level", hardware.microphone.name), "Show input level",
                                      partial(self.listen, hardware.microphone.name, False),
                                      "No recording is saved"))
            if speaker:
                buttons.append(Button(("test-sound", speaker), "Play test sound", partial(self.listen, speaker, True)))
            buttons.extend(Button(("audio-picker", name), f"Choose {name.lower()}…", partial(self.pick, name))
                           for name in ("Microphone", "Output"))
        else:
            buttons.append(Button("refresh-devices", "Refresh devices", self.inspect))
        buttons.append(Button(("audio-picker", "Voice"), "Choose voice…", partial(self.pick, "Voice"), voice))
        if not files.can_speak:
            buttons.append(downloads)
        return Panel("Audio", "\n".join(filter(None, details)), tuple(buttons))
