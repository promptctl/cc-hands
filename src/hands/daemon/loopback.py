"""One local right Shift recording. No recorder, transcription, session, or network connection."""

import asyncio
import threading
from collections.abc import Callable, Coroutine
from contextlib import AbstractContextManager, closing, suppress
from dataclasses import dataclass
from typing import Protocol

from hands.client.controller import Audio
from hands.clock import Clock
from hands.voice import coreaudio, devicechoice, eventtap, pushtotalk
from hands.voice.clips import RATE, SECOND, dbfs
from hands.voice.devicechoice import Choices, Closed, Endpoint, Named, OnDefault
from hands.voice.keys import tapped
from hands.voice.pushtotalk import KeyEvent, Released

type Progress = Callable[[str, str], bool]
type Tap = Callable[[Clock, Callable[[KeyEvent], None], Callable[[], None]], Callable[[], None]]
type Watch = Callable[[Callable[[], None]], AbstractContextManager[None]]


class Sound(Protocol):
    def play(self, audio: Audio) -> Coroutine[object, object, float]: ...
    def microphone(self, capture: Callable[[bytes], None]) -> AbstractContextManager[Callable[[], None]]: ...
    def close(self) -> None: ...


class Retry(Exception):
    """A reason safe to show and to record, never a driver's error text or device label."""


@dataclass(frozen=True)
class Route:
    microphone: Endpoint
    speaker: Endpoint


def selected(choices: Choices) -> Route:
    placement = devicechoice.placed(choices, coreaudio.hardware())

    def endpoint(target: devicechoice.DeviceTarget, choice: devicechoice.Choice, *, output: bool) -> Endpoint:
        side = "output" if output else "microphone"
        if isinstance(target, Closed):
            raise Retry(f"The {side} is off in Hands settings.")
        if isinstance(target, OnDefault) and isinstance(choice, Named):
            raise Retry(f"Reconnect the {side} chosen in Hands settings.")
        if not target.device:
            raise Retry(f"Choose a connected {side} in Sound settings.")
        return coreaudio.endpoint(target.device, output=output)

    route = Route(
        endpoint(placement.input, choices.input, output=False),
        endpoint(placement.output, choices.output, output=True),
    )
    if coreaudio.muted(route.speaker.device):
        raise Retry("Unmute the output and turn up its volume in Sound settings.")
    return route


def watch_key(clock: Clock, heard: Callable[[KeyEvent], None], lost: Callable[[], None]) -> Callable[[], None]:
    return eventtap.tap(clock, heard, interrupted=lost)


@dataclass(frozen=True)
class Trial:
    clock: Clock
    route: Callable[[], Route]
    devices: Callable[[Route], Sound]
    progress: Progress
    tap: Tap = watch_key
    watch: Watch = coreaudio.device_changes

    def check(self, expected: Route) -> None:
        work: Coroutine[object, object, None] = run(self, expected)
        asyncio.run(work)


async def run(trial: Trial, expected: Route) -> None:
    changed = threading.Event()
    lost = threading.Event()

    def ensure_open(title: str, message: str) -> None:
        if not trial.progress(title, message):
            raise Retry("Voice check paused. Reopen Hands to try again.")
        if lost.is_set():
            raise Retry("Hands lost the talk key. Check Input Monitoring and try again.")
        if changed.is_set() or trial.route() != expected:
            raise Retry("The audio devices changed. Check your microphone and output before trying again.")

    press = Gesture()
    failure = "Check your audio devices in Sound settings."
    try:
        with trial.watch(changed.set), closing(trial.devices(expected)) as devices:
            failure = "Hands couldn’t watch right Shift. Check Input Monitoring and reopen Hands."

            def tap(clock: Clock, into: Callable[[KeyEvent], None]) -> Callable[[], None]:
                return trial.tap(clock, into, lost.set)

            async with tapped(trial.clock, press.heard, tap):
                waiting = trial.clock.now() + 30
                while not press.started:
                    ensure_open("Hold right Shift by itself", "Keep holding until you see “Speak now”.")
                    if trial.clock.now() >= waiting:
                        raise Retry("Hands didn’t detect a hold. Check Input Monitoring and hold right Shift alone.")
                    await trial.clock.sleep(0.08)
                failure = "The microphone stopped. Check its connection and try again."
                ensure_open("Opening the microphone", "Keep holding right Shift.")
                if press.ended():
                    raise Retry("Keep holding right Shift until you see “Speak now”.")
                with devices.microphone(press.capture) as healthy:
                    end = trial.clock.now() + 8
                    while not press.ended():
                        healthy()
                        ensure_open("🎙 Speak now", "Say a few words, then release right Shift to hear them.")
                        if trial.clock.now() >= end:
                            raise Retry(
                                "The recording reached eight seconds. Release right Shift and try a shorter phrase."
                            )
                        await trial.clock.sleep(0.05)
                    healthy()
            samples = bytes(press.frames)
            level = dbfs(samples)
            if level is None or level < -60:
                raise Retry("The microphone heard too little sound. Check its input level and speak closer.")
            failure = "Playback stopped early. Check the output device and volume."
            title, detail = "Playing your voice", f"Listen on {expected.speaker.name}."
            ensure_open(title, detail)
            duration = len(samples) / SECOND
            audio = Audio(samples, RATE)
            play: Coroutine[object, object, float] = devices.play(audio)
            playing = asyncio.create_task(play)
            try:
                async with trial.clock.timeout(duration + 2):
                    while not playing.done():
                        await trial.clock.sleep(0.08)
                        ensure_open(title, detail)
                if playing.result() != duration:
                    raise Retry(failure)
            finally:
                if not playing.done():
                    _ = playing.cancel()
                    with suppress(asyncio.CancelledError):
                        _ = await playing
    except (OSError, RuntimeError, ValueError) as error:
        raise Retry(failure) from error
    finally:
        press.frames.clear()


class Gesture:
    """[LAW:no-ambient-temporal-coupling] Only a release of this deliberate hold can finish the clip."""

    def __init__(self) -> None:
        self.state: pushtotalk.PushToTalk = pushtotalk.Idle()
        self.started = False
        self.finished: KeyEvent | None = None
        self.frames = bytearray()

    def heard(self, event: KeyEvent) -> None:
        if self.finished:
            return
        self.state, moves = pushtotalk.step(self.state, event)
        if "start" in moves:
            self.started = True
        if "stop" in moves or "timeout" in moves:
            self.finished = event

    def ended(self) -> bool:
        if isinstance(self.finished, Released):
            return True
        if self.finished or not isinstance(self.state, pushtotalk.Talking):
            raise Retry("Hands missed the release. Let go of right Shift and try again.")
        return False

    def capture(self, frame: bytes) -> None:
        # Input callbacks and the release reach the same event loop. A late frame belongs to no check.
        if not self.finished and isinstance(self.state, pushtotalk.Talking):
            self.frames.extend(frame)
