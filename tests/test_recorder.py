"""The recorder: each clip kept on disk after the echo canceller, beside what hands was playing over it and in which voices, in
the clip's own format, in a directory of the run's own, written off the event loop once it ends; the store kept under its
cap by whole runs, oldest first; and anything that cannot be written failing its own unit with why."""

import asyncio
import contextlib
import json
import threading
import wave
import weakref
from collections.abc import Awaitable
from pathlib import Path
from typing import Protocol, cast, override

import numpy as np
import pytest
from conftest import running

from hands.core.playback import Own
from hands.sessions.audit import Entry
from hands.sessions.home import Home
from hands.sessions.wide import WideEvent, begun
from hands.virtualclock import VirtualClock
from hands.voice import recorder as recorders
from hands.voice.clipowner import HEARING_SECONDS, ClipOwner
from hands.voice.clips import RATE, Clip, Fate, Hearings, Playhead, Reference, Sound, Synthesis
from hands.voice.floorcontrol import Gate, GateWritten
from hands.voice.recorder import Recorder, track
from hands.voice.turnstop import Typed


class Unused:
    """A transcriber no test here gives a clip to."""

    async def transcribed(self, clip: Clip, sound: Sound) -> str | None:
        raise AssertionError("nothing here transcribes")


# Two sentences of hands', in two voices: the first from its start, the second 1.5 s into it.
ALBA = Playhead(Synthesis("alba", "Hands here.", begun(VirtualClock()), line=Own("Hands here.")), 0.0)
MARY = Playhead(Synthesis("mary", "Turn ended.", begun(VirtualClock()), line=Own("Turn ended.")), 1.5)


def tone(level: int, frames: int = 1) -> bytes:
    """`frames` of 10 ms every sample of which is `level`."""
    return level.to_bytes(2, "little", signed=True) * 160 * frames


def read(path: Path) -> tuple[int, int, bytes]:
    with wave.open(str(path), "rb") as kept:
        return kept.getnchannels(), kept.getframerate(), kept.readframes(kept.getnframes())


def events(recorded: list[Entry], name: str) -> list[WideEvent]:
    return [entry for entry in recorded if isinstance(entry, WideEvent) and entry.event == name]


async def kept(clock: VirtualClock, recorder: Recorder, clip: Clip, sound: Sound, recorded: list[Entry]) -> WideEvent:
    """The clip told to the recorder as the owner tells it, whole as it ends, and its writing run as the owner runs a
    hearing."""
    owner = ClipOwner(clock, Unused(), (recorder,), recorded.append)
    assert recorder.opened(clip, Sound(b"", b"", ())) == ()
    assert recorder.heard(sound) == ()
    [write] = recorder.ended(clip, "sent", sound)
    # As the owner's hearing lane runs it: one that fails is said on its event, and the lane hears on.
    with contextlib.suppress(Exception):
        await owner._heard(recorder, clip, write, begun(clock))
    return events(recorded, "hearing")[-1]


async def test_a_stalled_recording_releases_expired_audio_and_the_next_writes_are_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, errors: list[str]
) -> None:
    class Receipts(Protocol):
        def get(self) -> Awaitable[WideEvent]: ...
        def put_nowait(self, item: WideEvent, /) -> None: ...

    clock = VirtualClock()
    loop = asyncio.get_running_loop()
    started = asyncio.Future[None]()
    released = threading.Event()
    completions = cast(Receipts, asyncio.Queue[WideEvent]())
    resolved = cast(Receipts, asyncio.Queue[WideEvent]())
    sounds: dict[int, weakref.ReferenceType[Sound]] = {}
    writers: list[str] = []

    def record(entry: Entry) -> None:
        if isinstance(entry, WideEvent):
            if entry.event == "hearing":
                completions.put_nowait(entry)
            elif entry.event == "clip":
                resolved.put_nowait(entry)

    class Observed(Recorder):
        @override
        def ended(self, clip: Clip, fate: Fate, sound: Sound) -> Hearings:
            sounds[clip.number] = weakref.ref(sound)
            return super().ended(clip, fate, sound)

        @override
        def _written(self, name: str, sound: Sound, facts: dict[str, object]) -> Path:
            writers.append(name)
            return super()._written(name, sound, facts)

    original_recording = recorders.recording

    def recording(directory: Path, name: str, sound: Sound, facts: dict[str, object]) -> int:
        if name == "1":
            _ = loop.call_soon_threadsafe(started.set_result, None)
            _ = released.wait()
            raise OSError("the disk returned an error after the deadline")
        return original_recording(directory, name, sound, facts)

    monkeypatch.setattr(recorders, "recording", recording)
    recorder = Observed(clock, tmp_path, "run", record)
    owner = ClipOwner(clock, Unused(), (recorder,), record)
    gate = Gate()

    async with running([owner]) as run:
        async def clip(number: int) -> None:
            nonlocal gate
            opened = gate.after("start", "push-to-talk")
            gate = opened.after("drop", "push-to-talk")
            pcm = tone(number, 2)
            await run.worker.queue_frames([
                GateWritten(gate=opened), opened.framed(pcm, pcm, None, RATE, 1), GateWritten(gate=gate)
            ])
            assert (await resolved.get()).facts["clip"] == number

        try:
            await clip(1)
            await started
            clock.advance(HEARING_SECONDS)
            assert (await completions.get()).outcome == "failed"

            await clip(2)
            await clip(3)
            await clock.scheduled(clock.at + HEARING_SECONDS)
            clock.advance(5)
            await clip(4)
            # Let the clip resolution lane move past the last Sound without admitting another recording.
            await run.worker.queue_frame(Typed(text="still listening"))
            assert (await resolved.get()).facts["clip"] == 5
            assert sounds[4]() is None

            clock.advance(HEARING_SECONDS - 5)
            receipts = [await completions.get() for _ in range(3)]
            expired = f"TimeoutError: nothing after {HEARING_SECONDS:g} s"
            assert [(event.facts["clip"], event.error) for event in receipts] == [
                (2, expired), (3, expired), (4, "RuntimeError: the recorder has 2 clips waiting to be written")
            ]
            assert writers == ["1"]
            assert [number for number, sound in sounds.items() if sound() is not None] == [1]

            released.set()
            await clip(6)
            await clip(7)
            receipts = [await completions.get() for _ in range(2)]
            assert [(event.facts["clip"], event.outcome) for event in receipts] == [(6, "ok"), (7, "ok")]
        finally:
            released.set()

    assert writers == ["1", "6", "7"]
    assert errors.pop() == "recording clip 1 failed after its hearing ended"
    assert read(tmp_path / "run" / "6.cancelled.wav")[-1] == tone(6, 2)


async def test_a_clip_at_the_desk_is_kept_after_the_canceller_with_its_reference_and_voices(
    tmp_path: Path,
) -> None:
    clock = VirtualClock()
    recorded: list[Entry] = []
    directory = tmp_path / "clips" / "run"
    clip = Clip(7, "conversation mode")
    references = (Reference(tone(-1), RATE, 1, (ALBA,), True), Reference(tone(-2), RATE, 1, (ALBA, MARY), False), None)
    event = await kept(
        clock,
        Recorder(clock, tmp_path / "clips", "run", recorded.append),
        clip,
        Sound(tone(1) + tone(2, 2), tone(9, 3), references),
        recorded,
    )
    assert event.outcome == "ok"
    # The clip after the canceller, and what the speaker played against each 10 ms of it, sample for sample: silence where no TTS.
    assert read(directory / "7.cancelled.wav") == (1, RATE, tone(1) + tone(2, 2))
    assert read(directory / "7.reference.wav")[:2] == (1, RATE)
    assert len(read(directory / "7.reference.wav")[2]) == len(tone(1, 3))
    assert read(directory / "7.reference.wav")[2][-320:] == tone(0)
    assert json.loads((directory / "7.json").read_text()) == {
        "clip": 7,
        "opener": "conversation mode",
        "fate": "sent",
        "seconds": 0.03,
        "reference": True,
        "voices": ["alba"],
        "unreached": 0.01,
        # Each sentence hands said over it, from the 10 ms it began playing in, as far into it as it was, to the end of
        # the last.
        "said": [
            {"voice": "alba", "text": "Hands here.", "start": 0.0, "into": 0.0, "stop": 0.02},
            {"voice": "mary", "text": "Turn ended.", "start": 0.01, "into": 1.5, "stop": 0.02},
        ],
    }
    # [LAW:nothing-unseen] where it went, how long, whether what was played went with it, and the voices of hands' that
    # may be in it: not mary's, which reached nothing.
    assert (event.facts["kept"], event.facts["seconds"], event.facts["reference"], event.facts["voices"]) == (
        directory / "7.cancelled.wav",
        0.03,
        True,
        ("alba",),
    )


def test_what_the_speaker_played_is_put_in_the_clips_format_a_run_at_a_time_slot_for_slot() -> None:
    reference_rate = 24_000
    # Half a second of a 440 Hz tone, in stereo at the speaker's rate, in 10 ms references, then 10 ms of no TTS.
    wave_ = (8000 * np.sin(2 * np.pi * 440 * np.arange(reference_rate // 2) / reference_rate)).astype(np.int16)
    stereo = np.repeat(wave_, 2).tobytes()
    size = 4 * reference_rate // 100
    references = tuple(
        Reference(stereo[at : at + size], reference_rate, 2, (ALBA,), True) for at in range(0, len(stereo), size)
    )
    reference = np.frombuffer(track((*references, None)), np.int16).astype(np.float64)
    # One slot for each reference, the last silent; and the same tone at the clip's rate, past the resampler's edges.
    assert len(reference) == (len(references) + 1) * RATE // 100
    assert not reference[-RATE // 100 :].any()
    expected = 8000 * np.sin(2 * np.pi * 440 * np.arange(len(reference)) / RATE)
    middle = slice(RATE // 20, RATE // 2 - RATE // 20)
    assert np.max(np.abs(reference[middle] - expected[middle])) < 100


async def test_a_clip_at_the_phone_is_kept_with_nothing_said_to_have_played_over_it(tmp_path: Path) -> None:
    clock = VirtualClock()
    recorded: list[Entry] = []
    event = await kept(
        clock,
        Recorder(clock, tmp_path, "run", recorded.append),
        Clip(1, "phone push-to-talk"),
        Sound(tone(3), tone(3), None),
        recorded,
    )
    assert event.outcome == "ok"
    assert event.facts["reference"] is False
    assert read(tmp_path / "run" / "1.cancelled.wav") == (1, RATE, tone(3))
    assert not (tmp_path / "run" / "1.reference.wav").exists()


async def test_two_runs_named_alike_keep_their_clips_apart(tmp_path: Path) -> None:
    clock = VirtualClock()
    recorded: list[Entry] = []
    for level in (1, 2):
        await kept(
            clock,
            Recorder(clock, tmp_path, "2026-10-30T10-00-00Z", recorded.append),
            Clip(1, "push-to-talk"),
            Sound(tone(level), tone(level), ()),
            recorded,
        )
    assert read(tmp_path / "2026-10-30T10-00-00Z" / "1.cancelled.wav")[2] == tone(1)
    assert read(tmp_path / "2026-10-30T10-00-00Z-2" / "1.cancelled.wav")[2] == tone(2)


async def test_a_clip_that_cannot_be_written_fails_its_hearing_saying_why(tmp_path: Path) -> None:
    clock = VirtualClock()
    blocked = tmp_path / "file"
    blocked.write_text("in the way")
    recorded: list[Entry] = []
    event = await kept(
        clock,
        Recorder(clock, blocked / "clips", "run", recorded.append),
        Clip(1, "push-to-talk"),
        Sound(tone(3), tone(3), ()),
        recorded,
    )
    assert (event.outcome, event.error) == (
        "failed",
        f"NotADirectoryError: [Errno 20] Not a directory: '{blocked / 'clips'}'",
    )


def older(root: Path, name: str, size: int) -> None:
    """A run before this one, of `size` bytes of clips."""
    (root / name).mkdir(parents=True)
    (root / name / "1.cancelled.wav").write_bytes(bytes(size))


def _names(directory: Path) -> list[str]:
    return [path.name for path in directory.iterdir()]


def _size(directory: Path) -> int:
    return sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())


async def test_a_store_taken_over_its_cap_deletes_whole_runs_oldest_first_and_never_the_runs_own(
    tmp_path: Path,
) -> None:
    clock = VirtualClock()
    recorded: list[Entry] = []
    older(tmp_path, "2026-10-01T00-00-00Z", 10_000)
    older(tmp_path, "2026-10-02T00-00-00Z", 10_000)
    # This run's clip is about 3.3 KB: with both older runs the store is over 21 KB, under 14 KB without the oldest.
    recorder = Recorder(clock, tmp_path, "2026-10-03T00-00-00Z", recorded.append, cap=14_000)
    await kept(clock, recorder, Clip(1, "push-to-talk"), Sound(tone(1, 10), tone(1, 10), ()), recorded)
    [pruned] = events(recorded, "clips.pruned")
    assert sorted(await asyncio.to_thread(_names, tmp_path)) == ["2026-10-02T00-00-00Z", "2026-10-03T00-00-00Z"]
    kept_bytes = await asyncio.to_thread(_size, tmp_path)
    assert (pruned.outcome, pruned.facts["runs"], pruned.facts["freed"], pruned.facts["kept"]) == (
        "ok",
        ("2026-10-01T00-00-00Z",),
        10_000,
        kept_bytes,
    )
    # A cap this run alone is over deletes every other run, and keeps this one whole.
    recorder = Recorder(clock, tmp_path, "2026-10-04T00-00-00Z", recorded.append, cap=100)
    await kept(clock, recorder, Clip(1, "push-to-talk"), Sound(tone(1, 10), tone(1, 10), ()), recorded)
    assert await asyncio.to_thread(_names, tmp_path) == ["2026-10-04T00-00-00Z"]
    assert (tmp_path / "2026-10-04T00-00-00Z" / "1.cancelled.wav").exists()


async def test_development_pruning_keeps_an_app_recording_in_the_same_default_home(tmp_path: Path) -> None:
    clock = VirtualClock()
    recorded: list[Entry] = []
    app = Home(tmp_path, application=True)
    old = Home(tmp_path)
    older(app.clips, "app-run", 1000)
    older(old.clips, "old-run", 1000)
    recorder = Recorder(clock, old.clips, "new-run", recorded.append, cap=100)
    await kept(clock, recorder, Clip(1, "push-to-talk"), Sound(tone(1), tone(1), ()), recorded)
    [pruned] = events(recorded, "clips.pruned")
    assert pruned.facts["runs"] == ("old-run",)
    assert (app.clips / "app-run" / "1.cancelled.wav").read_bytes() == bytes(1000)


async def test_a_store_under_its_cap_deletes_nothing(tmp_path: Path) -> None:
    clock = VirtualClock()
    recorded: list[Entry] = []
    older(tmp_path, "2026-10-01T00-00-00Z", 10_000)
    await kept(
        clock,
        Recorder(clock, tmp_path, "2026-10-03T00-00-00Z", recorded.append, cap=14_000),
        Clip(1, "push-to-talk"),
        Sound(tone(1), tone(1), ()),
        recorded,
    )
    assert events(recorded, "clips.pruned") == []
    assert len(await asyncio.to_thread(_names, tmp_path)) == 2


async def test_a_run_alone_over_the_cap_prunes_nothing_and_never_walks_the_store_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = VirtualClock()
    recorded: list[Entry] = []
    walked: list[Path] = []
    measured = recorders.size

    def size(directory: Path) -> int:
        walked.append(directory)
        return measured(directory)

    monkeypatch.setattr(recorders, "size", size)
    recorder = Recorder(clock, tmp_path, "run", recorded.append, cap=100)
    for number in (1, 2, 3):
        await kept(clock, recorder, Clip(number, "push-to-talk"), Sound(tone(1, 10), tone(1, 10), ()), recorded)
    assert events(recorded, "clips.pruned") == []
    assert walked == []
    assert len(list((tmp_path / "run").glob("*.cancelled.wav"))) == 3
