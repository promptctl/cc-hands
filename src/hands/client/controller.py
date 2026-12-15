"""One native call owns its gestures, local decodes, and acknowledged playout."""

import asyncio
import base64
import json
from collections.abc import Awaitable, Callable, Coroutine, Mapping
from dataclasses import dataclass, field
from typing import Protocol

from hands.clock import Clock
from hands.voice.callprotocol import MAX_READBACK_BYTES
from hands.voice.pushtotalk import Idle, KeyEvent, PushToTalk, step


@dataclass(frozen=True)
class Audio:
    pcm: bytes
    rate: int


type Recognize = Callable[[int, bytes], Awaitable[str | None]]
type Render = Callable[[str], Awaitable[Audio]]
type Play = Callable[[Audio], Awaitable[float]]


@dataclass
class Recording:
    press: int
    opened: asyncio.Future[int | None]
    samples: bytearray = field(default_factory=bytearray)


class SpeechTasks(Protocol):
    def words(self, recording: Recording, decode: Recognize) -> Coroutine[object, object, None]: ...
    def speak(self, utterance: str, text: str, render: Render) -> Coroutine[object, object, None]: ...


class Controller:
    def __init__(
        self,
        clock: Clock,
        send: Callable[[str | bytes], None],
        recognize: Recognize | None,
        render: Render | None,
        play: Play,
        status: Callable[[str], None],
        arms: bool,
    ) -> None:
        self._speech: SpeechTasks = self
        self.clock = clock
        self.send = send
        self.recognize = recognize
        self.render = render
        self.play = play
        self.status = status
        self.arms = arms
        self.key: PushToTalk = Idle()
        self.before: bytearray | None = None
        self.current: Recording | None = None
        self.presses = 0
        self._presses: dict[int, Recording] = {}
        self._decoding: set[asyncio.Task[None]] = set()
        self._playback: dict[str, asyncio.Task[None]] = {}
        self._pcm: tuple[str, bytearray] | None = None
        self._speaker = asyncio.Lock()
        self.live = True

    def key_event(self, event: KeyEvent) -> None:
        if not self.live:
            return
        self.key, moves = step(self.key, event)
        for move in moves:
            match move:
                case "arm":
                    self.before = bytearray()
                    if self.arms:
                        self.send("arm")
                case "disarm":
                    if self.arms:
                        self.send("disarm")
                    self.before = None
                case "start":
                    if self.arms:
                        self._begin()
                case "drop":
                    self.before = None
                    if self.current is not None:
                        self.send("cancel")
                        _ = self._presses.pop(self.current.press, None)
                        self.current = None
                case "stop" | "timeout":
                    # Older hubs cannot cancel a press. Keep their audio local until the
                    # gesture completes so a lost tap can still discard the recording.
                    if not self.arms:
                        self._begin()
                    recording, self.current = self.current, None
                    assert recording is not None
                    self.send("release")
                    if self.recognize:
                        task = asyncio.create_task(self._speech.words(recording, self.recognize))
                        self._decoding.add(task)
                        task.add_done_callback(self._decoding.discard)
                    else:
                        _ = self._presses.pop(recording.press, None)

    def _begin(self) -> None:
        self.presses += 1
        recording = Recording(self.presses, asyncio.get_running_loop().create_future())
        self.current = recording
        self._presses[recording.press] = recording
        self.send("press")
        before, self.before = self.before, None
        if before:
            for i in range(0, len(before), 640):
                self.microphone(bytes(before[i : i + 640]))

    def microphone(self, samples: bytes) -> None:
        if not self.live:
            return
        if self.before is not None:
            self.before.extend(samples)
        elif self.current is not None:
            if self.recognize:
                self.current.samples.extend(samples)
            else:
                self.send(samples)

    async def words(self, recording: Recording, decode: Recognize) -> None:
        try:
            async with self.clock.timeout(60):
                clip = await recording.opened
                if clip is None:
                    return
                try:
                    words = await decode(clip, bytes(recording.samples))
                except Exception:
                    self.status("Local recognition failed for this turn.")
                    words = None
                if self.live:
                    self.send(json.dumps({"kind": "words", "press": recording.press, "clip": clip, "text": words}))
        except TimeoutError:
            self.status("The spoken turn timed out.")
        finally:
            _ = self._presses.pop(recording.press, None)

    def message(self, frame: Mapping[str, object]) -> None:
        if not self.live:
            return
        match frame:
            case {"kind": "opened", "press": int(press), "clip": int(clip)}:
                if (recording := self._presses.get(press)) is not None and not recording.opened.done():
                    recording.opened.set_result(clip)
            case {"kind": "unopened", "press": int(press), "why": str(why)}:
                if (recording := self._presses.get(press)) is not None and not recording.opened.done():
                    recording.opened.set_result(None)
                    self.status(why)
            case {"kind": "speak", "utterance": str(utterance), "text": str(text)}:
                if self.render and utterance not in self._playback:
                    self._playback[utterance] = asyncio.create_task(self._speech.speak(utterance, text, self.render))
            case {"kind": "pcm", "utterance": str(utterance), "samples": str(samples)}:
                if self._pcm is None or self._pcm[0] != utterance:
                    self._pcm = utterance, bytearray()
                try:
                    chunk = base64.b64decode(samples, validate=True)
                except ValueError:
                    self._pcm = None
                    return
                if len(self._pcm[1]) + len(chunk) > MAX_READBACK_BYTES:
                    self._pcm = None
                    return
                self._pcm[1].extend(chunk)
            case {"kind": "play", "utterance": str(utterance), "bytes": int(size), "rate": int(rate)}:
                received, self._pcm = self._pcm, None
                if (received is not None and received[0] == utterance and len(received[1]) == size
                    and size > 0 and size % 2 == 0 and 8000 <= rate <= 96000 and utterance not in self._playback):
                    audio = Audio(bytes(received[1]), rate)

                    async def supplied(_text: str) -> Audio:
                        return audio

                    render_audio: Render = supplied
                    self._playback[utterance] = asyncio.create_task(self._speech.speak(utterance, "", render_audio))
                else:
                    self.send(json.dumps({"kind": "played", "utterance": utterance, "seconds": 0}))
            case {"kind": "retire", "utterance": str(utterance)}:
                if self._pcm is not None and self._pcm[0] == utterance:
                    self._pcm = None
                if (task := self._playback.pop(utterance, None)) is not None:
                    _ = task.cancel()
            case _:
                pass

    async def speak(self, utterance: str, text: str, render: Render) -> None:
        seconds = 0.0
        try:
            async with self._speaker:
                audio = await render(text)
                seconds = await self.play(audio)
        except Exception:
            self.status("Local speech playback failed.")
        finally:
            _ = self._playback.pop(utterance, None)
        if self.live:
            self.send(json.dumps({"kind": "played", "utterance": utterance, "seconds": seconds}))

    def input_lost(self) -> None:
        if self.live and self.arms and self.current is not None:
            self.send("cancel")
        self.live = False

    async def close(self) -> None:
        self.live = False
        self.before = None
        self.current = None
        tasks = [*self._decoding, *self._playback.values()]
        for task in tasks:
            _ = task.cancel()
        if tasks:
            _ = await asyncio.gather(*tasks, return_exceptions=True)
        self._presses.clear()
