"""One local right Shift recording. No recorder, transcription, session, or network connection."""

import asyncio
import queue
import threading
from collections.abc import Callable, Coroutine, Generator
from contextlib import AbstractContextManager, closing, contextmanager, suppress
from dataclasses import dataclass
from typing import Protocol

from hands.client.media import Playable
from hands.clock import Clock
from hands.threads import settles_off_loop
from hands.voice import coreaudio, devicechoice, eventtap, pushtotalk
from hands.voice.clips import RATE, SECOND, dbfs
from hands.voice.devicechoice import Choices, Closed, Endpoint, Named, OnDefault
from hands.voice.pushtotalk import KeyEvent, Released

type Progress = Callable[[str, str], bool]
type Tap = Callable[[Clock, Callable[[KeyEvent], None], Callable[[], None]], Callable[[], None]]
type Watch = Callable[[Callable[[], None]], AbstractContextManager[None]]


class Sound(Protocol):
    def play(self, audio: Playable) -> Coroutine[object, object, float]: ...
    def record(self, capture: Callable[[bytes], None]) -> AbstractContextManager[Callable[[], None]]: ...
    def close(self) -> None: ...


class Retry(Exception):
    """A reason safe to show and to record, never a driver's error text or device label."""


class Recording:
    """[LAW:single-enforcer] The audio callbacks and supervisor share this one revocable sample buffer."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frames: bytearray | None = bytearray()

        self._state: pushtotalk.PushToTalk = pushtotalk.Idle()
        self._finished: KeyEvent | None = None
        self._chord = False

    def heard(self, event: KeyEvent) -> None:
        # [LAW:no-ambient-temporal-coupling] Release and input meet here on their own threads.
        # A driver call on the worker loop can stall indefinitely, so never enqueue either there.
        with self._lock:
            if self._finished or self._frames is None:
                return
            self._state, moves = pushtotalk.step(self._state, event)
            if (
                (isinstance(self._state, pushtotalk.Typing) and "disarm" in moves)
                or (isinstance(event, pushtotalk.OtherInput) and event.shift_chord)
            ):
                self._chord = True
            if "stop" in moves or "timeout" in moves:
                self._finished = event

    def instruction(self) -> str:
        with self._lock:
            if self._chord:
                return "Another key or shortcut interrupted right Shift. Release the keys and hold right Shift alone."
            return "Keep holding until you see “Speak now”."

    def ready(self, now: float) -> bool:
        with self._lock:
            if isinstance(self._state, pushtotalk.Arming) and now >= self._state.since + pushtotalk.LONG_PRESS_SECONDS:
                self._state, _ = pushtotalk.step(self._state, pushtotalk.LongPressed(self._state.since))
            return isinstance(self._state, pushtotalk.Talking)

    def ended(self) -> bool:
        with self._lock:
            if isinstance(self._finished, Released):
                return True
            if self._finished or not isinstance(self._state, pushtotalk.Talking):
                raise Retry("Hands missed the release. Let go of right Shift and try again.")
            return False

    def capture(self, frame: bytes) -> None:
        with self._lock:
            if self._frames is not None and isinstance(self._state, pushtotalk.Talking) and not self._finished:
                self._frames.extend(frame)

    def __getitem__(self, segment: slice) -> bytes:
        with self._lock:
            return b"" if self._frames is None else bytes(self._frames[segment])

    def __len__(self) -> int:
        with self._lock:
            return 0 if self._frames is None else len(self._frames)

    def discard(self) -> None:
        with self._lock:
            if self._frames is not None:
                self._frames.clear()
                self._frames = None


class Operation:
    """One driver operation. The worker can publish progress but cannot reach a later window."""

    rate = RATE

    def __init__(self, checking: Callable[[], bool] = lambda: True) -> None:
        self.pcm = Recording()
        self._key = threading.Lock()
        self._stop: Callable[[], None] | None = None
        self.checking = checking
        self.cancelled = threading.Event()
        self.updates: queue.SimpleQueue[tuple[str, str]] = queue.SimpleQueue()

    def active(self) -> bool:
        return not self.cancelled.is_set() and self.checking()

    @contextmanager
    def listen(self, tap: Tap, clock: Clock, lost: Callable[[], None]) -> Generator[None]:
        def heard(event: KeyEvent) -> None:
            if self.active():
                self.pcm.heard(event)

        stop = tap(clock, heard, lost)
        with self._key:
            if not self.active():
                stop()
                raise Retry("The voice check closed while starting the talk key.")
            self._stop = stop
        try:
            yield
        finally:
            self.detach()

    def detach(self) -> None:
        with self._key:
            if self._stop:
                self._stop()
                self._stop = None

    def close(self) -> None:
        self.cancelled.set()
        self.pcm.discard()
        self.detach()

    def report(self, title: str, detail: str) -> bool:
        self.updates.put((title, detail))
        return self.active()


async def supervised[T](
    clock: Clock, checking: Callable[[], bool], progress: Progress, work: Callable[[Operation], T]
) -> T:
    # [LAW:no-ambient-temporal-coupling] CoreAudio can stop returning even from close().
    # The thread with the deadline must never enter the driver or wait on a stuck worker at exit.
    operation = Operation(checking)
    finished = settles_off_loop(lambda: work(operation), "local voice check")
    deadline = clock.now() + 10
    try:
        while True:
            if not operation.active():
                raise Retry("Voice check paused. Reopen Hands to try again.")
            while not operation.updates.empty():
                if not progress(*operation.updates.get_nowait()):
                    raise Retry("Voice check paused. Reopen Hands to try again.")
                deadline = clock.now() + 10
            if finished.done():
                return finished.result()
            if clock.now() >= deadline:
                raise Retry("An audio device stopped responding. Check its connection and reopen Hands.")
            await clock.sleep(0.05)
    finally:
        # Invalidate callbacks even if the driver outlives this check and the window reopens.
        operation.close()
        if not finished.done():
            _ = finished.cancel()


@dataclass(frozen=True)
class Route:
    microphone: Endpoint
    speaker: Endpoint


def selected(
    choices: Choices,
    hardware: devicechoice.Hardware,
    describe: Callable[[int, bool], Endpoint],
    muted: Callable[[int], bool],
) -> Route:
    placement = devicechoice.placed(choices, hardware)

    def endpoint(target: devicechoice.DeviceTarget, choice: devicechoice.Choice, *, output: bool) -> Endpoint:
        side = "output" if output else "microphone"
        if isinstance(target, Closed):
            raise Retry(f"The {side} is off in Hands settings.")
        if isinstance(target, OnDefault) and isinstance(choice, Named):
            raise Retry(f"Reconnect the {side} chosen in Hands settings.")
        if not target.device:
            raise Retry(f"Choose a connected {side} in Sound settings.")
        return describe(target.device, output)

    route = Route(
        endpoint(placement.input, choices.input, output=False),
        endpoint(placement.output, choices.output, output=True),
    )
    if muted(route.speaker.device):
        raise Retry("Unmute the output and turn up its volume in Sound settings.")
    return route


def watch_key(clock: Clock, heard: Callable[[KeyEvent], None], lost: Callable[[], None]) -> Callable[[], None]:
    return eventtap.tap(clock, heard, interrupted=lost)


@dataclass(frozen=True)
class Trial:
    clock: Clock
    route: Callable[[], Route]
    devices: Callable[[Route, Callable[[], bool]], Sound]
    progress: Progress
    tap: Tap = watch_key
    watch: Watch = coreaudio.device_changes

    def check(self, expected: Route, operation: Operation | None = None) -> None:
        work: Coroutine[object, object, None] = run(self, expected, operation or Operation())
        asyncio.run(work)


async def run(trial: Trial, expected: Route, operation: Operation) -> None:
    changed = threading.Event()
    lost = threading.Event()

    deadline: float | None = None

    def accepted() -> bool:
        return (
            not changed.is_set()
            and not lost.is_set()
            and operation.active()
            and (deadline is None or trial.clock.now() < deadline)
        )

    def ensure_open(title: str, message: str) -> None:
        if not operation.active() or not trial.progress(title, message):
            raise Retry("Voice check paused. Reopen Hands to try again.")
        if lost.is_set():
            raise Retry("Hands lost the talk key. Check Input Monitoring and try again.")
        if changed.is_set() or trial.route() != expected:
            raise Retry("The audio devices changed. Check your microphone and output before trying again.")

    recording = operation.pcm
    failure = "Check your audio devices in Sound settings."
    try:
        with trial.watch(changed.set), closing(trial.devices(expected, accepted)) as devices:
            failure = "Hands couldn’t watch right Shift. Check Input Monitoring and reopen Hands."

            with operation.listen(trial.tap, trial.clock, lost.set):
                waiting = trial.clock.now() + 30
                while not recording.ready(trial.clock.now()):
                    ensure_open("Hold right Shift by itself", recording.instruction())
                    if trial.clock.now() >= waiting:
                        raise Retry(f"Hands didn’t detect a hold. {recording.instruction()}")
                    await trial.clock.sleep(0.08)
                failure = "The microphone stopped. Check its connection and try again."
                ensure_open("Opening the microphone", "Keep holding right Shift.")
                if recording.ended():
                    raise Retry("Keep holding right Shift until you see “Speak now”.")
                deadline = trial.clock.now() + 8
                with devices.record(recording.capture) as healthy:
                    while True:
                        if trial.clock.now() >= deadline:
                            raise Retry(
                                "The recording reached eight seconds. Release right Shift and try a shorter phrase."
                            )
                        healthy()
                        if recording.ended():
                            break
                        ensure_open("🎙 Speak now", "Say a few words, then release right Shift to hear them.")
                        await trial.clock.sleep(0.05)
            level = dbfs(recording[:])
            if level is None or level < -60:
                raise Retry("The microphone heard too little sound. Check its input level and speak closer.")
            failure = "Playback stopped early. Check the output device and volume."
            title, detail = "Playing your voice", f"Listen on {expected.speaker.name}."
            ensure_open(title, detail)
            duration = len(operation.pcm) / SECOND
            if not duration:
                raise Retry("Voice check paused. Reopen Hands to try again.")
            deadline = trial.clock.now() + duration + 2
            play: Coroutine[object, object, float] = devices.play(operation)
            playing = asyncio.create_task(play)
            try:
                async with trial.clock.timeout(deadline - trial.clock.now()):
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
        operation.pcm.discard()
