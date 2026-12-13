"""Streaming speech recognition with diarization: each clip's words heard while it is open, each with its speaker, a
hearing for each step the diarizer commits, one session for the run, and the real pair hearing words in every clip conversation
mode would close, none in noise, and each word from the speaker who said it."""

import contextlib
import itertools
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast, override

import echoes
import echoscore
import numpy as np
import pytest
import soundfile
from breakoff import BrokenOff, broken_off_in_its_wait
from conftest import model_facts
from listening import BUFFER, LEAD, SHAPES, Live, tapped, turn
from loguru import logger
from numpy import concatenate
from recordings import Dated

from hands import footprint
from hands.clock import SYSTEM
from hands.sessions.audit import Entry
from hands.sessions.wide import WideEvent, begun
from hands.voice import deskdriver, hub, memory, mlxthread, streaming
from hands.voice.clipowner import ClipOwner
from hands.voice.clips import Clip, Fate, Sound
from hands.voice.mlxthread import OnMLX
from hands.voice.streaming import (
    CHUNK,
    MEL_HOP,
    STEP,
    Active,
    Closed,
    Decoded,
    DiarizerState,
    Ended,
    Said,
    Samples,
    Session,
    Spoken,
    StreamingRecognizer,
    steps,
    through,
)

FIXTURES = Path(__file__).parent / "fixtures"


def said(*texts: str | tuple[int, str]) -> Spoken:
    """What a feed decoded: each text speaker 0's, unless it names its speaker."""
    return tuple(Said(*text) if isinstance(text, tuple) else Said(0, text) for text in texts)


NOTHING_CLOSED = Closed(frozenset(), ())


@dataclass
class Scripted:
    """The run's session as the tests script it: each time it is fed, what it decodes, oldest first, nothing once the
    script runs out; each time it is closed, what that closes, closing nothing once that script runs out; and every feed
    it is to fail, counted from 0."""

    spoken: list[Spoken]
    failing: frozenset[int] = frozenset()
    closing: list[Closed] = field(default_factory=list[Closed])
    fed: list[Samples] = field(default_factory=list[Samples])
    # Where the diarizer heard each speaker, a feed's at a time, as `spoken` is scripted.
    active: list[tuple[Active, ...]] = field(default_factory=list[tuple[Active, ...]])

    def decoded(self, on: OnMLX, samples: Samples) -> Decoded:
        self.fed.append(samples)
        if len(self.fed) - 1 in self.failing:
            raise RuntimeError("Metal ran out of memory")
        return Decoded(self.spoken.pop(0) if self.spoken else (), self.active.pop(0) if self.active else ())

    def closed(self, on: OnMLX) -> Closed:
        return self.closing.pop(0) if self.closing else NOTHING_CLOSED


class Unused:
    """A transcriber no test here gives a clip to."""

    async def transcribed(self, clip: Clip, sound: Sound) -> str | None:
        raise AssertionError("nothing here transcribes")


def pcm(samples: Samples) -> bytes:
    return (samples * 32768).astype(np.int16).tobytes()


def decoded_as_captured(samples: Samples) -> Samples:
    """`samples` as a clip carries them: through 16-bit audio and back."""
    return np.frombuffer(pcm(samples), np.int16).astype(np.float32) / np.float32(32768)


# The samples of a diarizer's step after the run's first, which a hearing follows each of.
STEPPED = STEP * MEL_HOP


def hearings(recorded: list[Entry]) -> list[WideEvent]:
    return [
        entry
        for entry in recorded
        if isinstance(entry, WideEvent) and entry.event == "hearing" and entry.facts["listener"] == "streaming"
    ]


@dataclass
class Rig:
    """The listener, the clip owner running its hearings as a pipeline's would, and what they recorded."""

    listener: StreamingRecognizer
    owned: ClipOwner
    recorded: list[Entry]

    async def run(self, clip: Clip, told: tuple[object, ...]) -> None:
        for hearing in told:
            # As the owner's hearing lane runs each: one that fails is said on its event, and the lane hears on.
            with contextlib.suppress(Exception):
                await self.owned._heard(self.listener, clip, hearing, begun(SYSTEM))

    async def opened(self, clip: Clip, before: Samples) -> None:
        await self.run(clip, self.listener.opened(clip, Sound(pcm(before), pcm(before), None)))

    async def heard(self, clip: Clip, samples: Samples, frame: int = STEPPED) -> None:
        """`samples` of `clip`, given in frames of `frame` samples, and every hearing they bring run."""
        for start in range(0, len(samples), frame):
            piece = pcm(samples[start : start + frame])
            await self.run(clip, self.listener.heard(Sound(piece, piece, None)))

    async def ended(self, clip: Clip, fate: Fate) -> None:
        await self.run(clip, self.listener.ended(clip, fate, Sound(b"", b"", None)))

    def told(self) -> list[tuple[object, object, object]]:
        """What each hearing came to: its outcome, what it heard, and the words on its event: those each speaker added
        while the clip was open, and each speaker's whole as it ended."""
        return [
            (event.outcome, event.facts["heard"], event.facts.get("added", event.facts.get("words")))
            for event in hearings(self.recorded)
        ]


def rigged(session: Session) -> Rig:
    recorded: list[Entry] = []
    listener = StreamingRecognizer(SYSTEM, lambda _gating: lambda _on: session, recorded.append)
    return Rig(listener, ClipOwner(SYSTEM, Unused(), (listener,), recorded.append), recorded)


def sound(seconds: float, level: float = 0.1) -> Samples:
    return np.full(round(seconds * streaming.RATE), level, np.float32)


CLIP = Clip(1, "conversation mode")


def seconds(samples: int) -> float:
    return samples / streaming.RATE


async def test_a_clips_words_are_heard_while_it_is_open_each_hearing_the_words_it_added() -> None:
    rig = rigged(Scripted([(), (), said("wait,"), said(" not"), ()]))
    await rig.opened(CLIP, sound(0))
    # The opening is fed first, with nothing kept from before it. The first step needs 5216 samples, so the second
    # frame of the clip completes it; one hearing for each step after, saying the words it added, until one adds none.
    await rig.heard(CLIP, sound(seconds(4 * STEPPED)))
    assert rig.told() == [("ok", "words", said("wait,")), ("ok", "words", said("not")), ("ok", "nothing", ())]


async def test_a_hearing_follows_the_feed_that_completes_a_step_however_the_clip_is_framed() -> None:
    rig = rigged(Scripted([*[()] * 17, said("stop")]))
    await rig.opened(CLIP, sound(0))
    # 20 ms buffers: the diarizer's first step waits for 5216 samples, so the 17th buffer completes it, and only it is heard.
    await rig.heard(CLIP, sound(0.32), frame=BUFFER)
    assert rig.told() == []
    await rig.heard(CLIP, sound(0.02), frame=BUFFER)
    assert rig.told() == [("ok", "words", said("stop"))]
    # The next completes 3840 samples on, in the 29th.
    await rig.heard(CLIP, sound(0.22), frame=BUFFER)
    assert len(rig.told()) == 1
    await rig.heard(CLIP, sound(0.02), frame=BUFFER)
    assert len(rig.told()) == 2


async def test_each_speakers_words_are_kept_apart_as_they_are_heard_and_as_the_clip_ends() -> None:
    rig = rigged(Scripted([(), (), said("is it", (1, "yes")), said(" done")]))
    await rig.opened(CLIP, sound(0))
    await rig.heard(CLIP, sound(seconds(3 * STEPPED)))
    await rig.ended(CLIP, "sent")
    # What barges in is every speaker's words; which speaker said them is on the event.
    assert [
        (event.facts["heard"], event.facts.get("added", event.facts.get("words"))) for event in hearings(rig.recorded)
    ] == [
        ("words", said("is it", (1, "yes"))),
        ("words", said("done")),
        ("words", said("is it done", (1, "yes"))),
    ]


async def test_the_full_stop_that_ends_the_last_clip_is_no_word_of_this_one() -> None:
    rig = rigged(Scripted([(), (), said("."), said(" he went")]))
    await rig.opened(CLIP, sound(0))
    await rig.heard(CLIP, sound(seconds(3 * STEPPED)))
    assert rig.told() == [("ok", "nothing", ()), ("ok", "words", said("he went"))]


def test_the_silence_after_a_clip_runs_until_the_chunk_holding_its_last_sample_is_committed() -> None:
    # A clip ending at 9600 samples: its last sample is in mel frame 61, chunk 3, so the diarizer must commit through
    # 64 frames, which its third step does, at 12896 samples.
    assert (CHUNK, through(9600)) == (16, 12_896)
    # The silence ends on the sample that completes that step, no later.
    assert steps(12_895) < steps(12_896)


async def test_each_clip_is_heard_from_what_it_kept_before_it_opened_to_the_silence_after_it() -> None:
    session = Scripted([(), said("turn it"), said("."), said(" and the"), (), ()])
    rig = rigged(session)
    first, second = Clip(1, "conversation mode"), Clip(2, "push-to-talk")
    await rig.opened(first, sound(0.5, 0.25))
    await rig.heard(first, sound(0.2, 0.25))
    await rig.ended(first, "sent")
    await rig.opened(second, sound(0.1, 0.5))
    await rig.heard(second, sound(0.2, 0.5))
    await rig.ended(second, "dropped")
    # What the stream heard, in order: each clip, and the silence after it until the diarizer has committed the chunk
    # holding its last sample; the second clip starts where that silence ended.
    assert [(len(fed), round(float(fed[0]), 2)) for fed in session.fed] == [
        (8_000, 0.25),
        (3_200, 0.25),
        (5_536, 0.0),
        (1_600, 0.5),
        (3_200, 0.5),
        (2_880, 0.0),
    ]
    # The first clip's full stop is its own, decoded in the silence after it, and only its end says it.
    assert rig.told() == [
        ("ok", "nothing", ()),
        ("ok", "words", said("turn it")),
        ("ok", "words", said("turn it.")),
        ("ok", "words", said("and the")),
        ("ok", "words", said("and the")),
    ]


async def test_a_clip_that_ends_is_heard_through_the_silence_after_it_and_told_whole_with_its_fate() -> None:
    rig = rigged(Scripted([(), said("the parser"), said(" is fixed")]))
    await rig.opened(CLIP, sound(0))
    await rig.heard(CLIP, sound(seconds(2 * STEPPED)))
    await rig.ended(CLIP, "sent")
    *_, whole = hearings(rig.recorded)
    # The words after it closed cut nothing: the clip is no longer open.
    assert (whole.facts["fate"], whole.facts["words"], whole.facts["seconds"], whole.facts["barge_in"]) == (
        "sent",
        said("the parser is fixed"),
        0.48,
        False,
    )
    # The clip's last sample is in the run's fourth chunk, so the silence runs to the step that commits it: the run fed
    # through 12896 samples.
    assert whole.facts["silence"] == 0.326


async def test_a_clips_close_ends_it_with_its_last_words_and_none_of_them_come_out_in_the_next() -> None:
    # The close decodes each stream's last token, which feeding alone leaves pending: speaker 0's " done", and a word
    # of speaker 1, who said nothing else in the clip.
    rig = rigged(
        Scripted(
            [(), (), said("is it"), (), (), (), said("stop")],
            closing=[Closed(frozenset({0, 1}), said(" done", (1, "yes")))],
        )
    )
    for clip in (Clip(1, "conversation mode"), Clip(2, "conversation mode")):
        await rig.opened(clip, sound(0))
        await rig.heard(clip, sound(seconds(2 * STEPPED)))
        await rig.ended(clip, "sent")
    assert rig.told() == [
        ("ok", "words", said("is it")),
        ("ok", "words", said("is it done", (1, "yes"))),
        ("ok", "nothing", ()),
        ("ok", "words", said("stop")),
        ("ok", "words", said("stop")),
    ]
    # [LAW:nothing-unseen] each clip's end says whose streams it closed and what the close, not the feed, decoded.
    assert [
        (event.facts["closed"], event.facts["closing"]) for event in hearings(rig.recorded) if "closed" in event.facts
    ] == [
        (frozenset({0, 1}), said(" done", (1, "yes"))),
        (frozenset(), ()),
    ]


async def test_a_clip_nothing_was_said_in_ends_with_no_words() -> None:
    rig = rigged(Scripted([]))
    await rig.opened(CLIP, sound(0))
    await rig.heard(CLIP, sound(seconds(2 * STEPPED)))
    await rig.ended(CLIP, "dropped")
    assert rig.told() == [("ok", "nothing", ()), ("ok", "nothing", ())]


async def test_decoding_that_fails_breaks_the_runs_stream_and_each_clip_from_it_on_fails_once_as_it_ends() -> None:
    # The models' caches are left in a state nothing vouches for, and the grid hearings are timed on with them.
    session = Scripted([(), (), (), said("stop")], failing=frozenset({2}))
    rig = rigged(session)
    logged: list[Any] = []
    sink = logger.add(lambda message: logged.append(message.record), level="ERROR")
    try:
        for number in (1, 2):
            await rig.opened(Clip(number, "conversation mode"), sound(0))
            await rig.heard(Clip(number, "conversation mode"), sound(seconds(2 * STEPPED)))
            await rig.ended(Clip(number, "conversation mode"), "sent")
    finally:
        logger.remove(sink)
    # Where in the pair it broke is said once, with what was raised there.
    [broke] = logged
    assert broke["exception"].value.args == ("Metal ran out of memory",)
    failed = ("failed", "RuntimeError: decoding failed: RuntimeError: Metal ran out of memory")
    # The second clip, further along the run's grid, completes two steps.
    assert [(event.outcome, event.error) for event in hearings(rig.recorded)] == [
        ("ok", None),
        failed,
        ("ok", None),
        ("ok", None),
        failed,
    ]
    # Nothing is fed to the models once they broke.
    assert len(session.fed) == 3


async def test_a_speakers_words_cut_hands_off_from_when_they_were_first_heard() -> None:
    # Half a second kept from before the clip opened; the speaker first heard in the run's eighth frame, 0.06 s after it.
    session = Scripted([(), said("stop")], active=[(), (Active(0, 7), Active(0, 8))])
    stream = streaming.Stream(session)
    mlxthread.call(lambda on: stream.opened(on, sound(0.5), 0))
    mlxthread.call(lambda on: stream.heard(on, sound(seconds(STEPPED))))
    since = stream.said()
    assert since.added == said("stop")
    assert since.barge_in_at == pytest.approx(0.06)


def test_a_sound_the_diarizer_took_for_a_speaker_with_no_words_in_it_cuts_nothing() -> None:
    session = Scripted([(), ()], active=[(), (Active(0, 7), Active(0, 8))])
    stream = streaming.Stream(session)
    mlxthread.call(lambda on: stream.opened(on, sound(0.5), 0))
    mlxthread.call(lambda on: stream.heard(on, sound(seconds(STEPPED))))
    assert stream.said().barge_in_at is None


def test_a_speaker_marked_only_where_the_clip_has_no_samples_was_first_heard_nowhere_and_cuts_nothing() -> None:
    # Speaker 0 only in frame 40, 3.2 s into a run whose clip is 0.48 s: in the silence after it.
    stream = streaming.Stream(Scripted([(), said("stop")], active=[(), (Active(0, 40),)]))
    mlxthread.call(lambda on: stream.opened(on, sound(0), 0))
    mlxthread.call(lambda on: stream.heard(on, sound(seconds(2 * STEPPED))))
    since = stream.said()
    assert since.added == said("stop")
    assert since.barge_in_at is None


def loaded(recorded: list[Entry]) -> list[WideEvent]:
    return [entry for entry in recorded if isinstance(entry, WideEvent) and entry.event == "streaming.loaded"]


async def test_clips_spoken_while_the_models_load_are_heard_once_they_have() -> None:
    recorded: list[Entry] = []
    go = threading.Event()

    def slow(_gating: int) -> Callable[[OnMLX], Session]:
        go.wait()
        return lambda _on: Scripted([(), said("hello")])

    listener = StreamingRecognizer(SYSTEM, slow, recorded.append)
    rig = Rig(listener, ClipOwner(SYSTEM, Unused(), (listener,), recorded.append), recorded)
    try:
        # The clip, given while the fetch holds the load up: the session that hears its words is made only after it.
        await rig.opened(CLIP, sound(0))
        given = [
            hearing
            for _ in range(2)
            for hearing in listener.heard(Sound(pcm(sound(seconds(STEPPED))), pcm(sound(seconds(STEPPED))), None))
        ]
        assert (loaded(recorded), rig.told()) == ([], [])
    finally:
        # A fetch never let go of would hold the stream's line for the rest of the run.
        go.set()
    await rig.run(CLIP, tuple(given))
    assert rig.told() == [("ok", "words", said("hello"))]
    [load] = loaded(recorded)
    assert (load.outcome, model_facts(load)) == (
        "ok",
        {
            "model": hub.STREAMING.repo,
            "revision": hub.STREAMING.revision,
            "diarization": hub.DIARIZATION.repo,
            "diarization_revision": hub.DIARIZATION.revision,
            "preset": "ultra_low",
            "hangover_chunks": streaming.HANGOVER_CHUNKS,
            "transcription_delay_ms": 160,
        },
    )


async def test_models_that_fail_to_load_fail_each_clip_once_saying_why() -> None:
    recorded: list[Entry] = []

    def unreachable(_gating: int) -> Callable[[OnMLX], Session]:
        raise OSError("the hub is unreachable")

    listener = StreamingRecognizer(SYSTEM, unreachable, recorded.append)
    rig = Rig(listener, ClipOwner(SYSTEM, Unused(), (listener,), recorded.append), recorded)
    for number in (1, 2):
        await rig.opened(Clip(number, "conversation mode"), sound(0))
        await rig.heard(Clip(number, "conversation mode"), sound(seconds(2 * STEPPED)))
        await rig.ended(Clip(number, "conversation mode"), "sent")
    failed = ("failed", "RuntimeError: the models did not load: OSError: the hub is unreachable")
    assert [(event.outcome, event.error) for event in hearings(recorded)] == [
        ("ok", None),
        failed,
        ("ok", None),
        ("ok", None),
        failed,
    ]
    [load] = loaded(recorded)
    assert (load.outcome, load.error) == ("failed", "OSError: the hub is unreachable")


def test_a_recognizer_that_frames_the_run_with_another_fft_is_refused_before_a_session_is_made(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # `through` places a clip's last mel frame by the recognizer's FFT, which the session does not check against the
    # diarizer's.
    import mlx_audio.stt

    def recognizer(*_args: object, **_kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(preprocessor_config=SimpleNamespace(n_fft=400))

    monkeypatch.setattr(mlx_audio.stt, "load", recognizer)
    with pytest.raises(ValueError, match="FFT of 400; hands places a clip's last mel frame on 512"):
        mlxthread.call(
            lambda on: streaming.load(on, Path("recognizer"), Path("diarization"), streaming.HANGOVER_CHUNKS)
        )


def test_a_speaker_is_the_number_the_session_gave_them() -> None:
    assert streaming.speaker("speaker_3") == 3
    with pytest.raises(ValueError, match="'hands'"):
        streaming.speaker("hands")


# The real pair, on real sound: the weights are fetched into the Hugging Face cache the first time, and CI keeps that
# cache. It runs on MLX's default device, and is the only pair loaded while it is held (conftest's `Pairs`). A test heard
# through `pair_session` hears what the pair decoded for each of its runs; the tests that ask for the pair themselves are
# its adapter's contract: what hands' session of it does that no recording can, decoding, numbering each speaker, closing a
# clip and dating each token on the pair itself. The fixtures are clips separated by half a second of
# exact zeros, which speech never holds for that long.
GAP = streaming.RATE // 2


@pytest.fixture
def paired(pair: streaming.Paired) -> streaming.Paired:
    """The pair's session as a run begins it: nothing heard, nobody numbered."""
    mlxthread.call(pair.reset)
    return pair


def fixture_clips(name: str) -> list[Samples]:
    audio, rate = cast(tuple[Samples, int], soundfile.read(FIXTURES / name, dtype="float32"))  # (untyped in soundfile)
    assert rate == streaming.RATE
    # Every window of GAP samples that is all exact zeros, from the running count of zeros: a sliding window's sum in one pass.
    zeros = np.concatenate([[0], np.cumsum(audio == 0)])
    silent = zeros[GAP:] - zeros[:-GAP] == GAP
    gaps = np.flatnonzero(np.diff(np.concatenate([[False], silent, [False]]).astype(np.int8)))
    edges = [
        0,
        *(edge + offset for edge, offset in zip(gaps, [0, GAP - 1] * (len(gaps) // 2), strict=True)),
        len(audio),
    ]
    return [audio[start:end] for start, end in zip(edges[0::2], edges[1::2], strict=True)]


def spoken_words(spoken: Spoken) -> list[tuple[int, str]]:
    """Each word each speaker said, in lower case, with no punctuation."""
    return [(said.speaker, word) for said in spoken for word in re.findall(r"[\w']+", said.text.lower())]


class Stepped:
    """mlx-audio's session as `Paired` reads it: what it was fed, feed by feed, and the count of it the session keeps."""

    def __init__(self) -> None:
        self.fed: list[Samples] = []
        self._frontend = SimpleNamespace(total_samples=0)
        self._push_features = None

    def feed(self, samples: Samples) -> list[Any]:
        self.fed.append(samples)
        self._frontend.total_samples += len(samples)
        return []

    def reset(self) -> None:
        self.fed = []
        self._frontend.total_samples = 0


class Undiarized:
    """A diarizer nothing here reads: `Paired` thresholds the session's own probabilities as it takes each chunk."""

    def init_streaming_state(self) -> DiarizerState:
        raise AssertionError("nothing here reads the diarizer")

    def feed(self, _samples: Samples, _state: DiarizerState, /) -> tuple[object, DiarizerState]:
        raise AssertionError("nothing here reads the diarizer")


def test_the_session_is_fed_nothing_until_a_feed_completes_a_step_and_then_all_of_it_in_order() -> None:
    session = Stepped()
    paired = streaming.Paired(session, Undiarized())
    # Each diarizer step costs the session a feed, and a feed reads the GPU, so 20 ms buffers between steps must not.
    run = np.arange(32000, dtype=np.float32)
    frames = [run[start : start + BUFFER] for start in range(0, len(run), BUFFER)]
    told = [mlxthread.call(lambda on, frame=frame: paired.decoded(on, frame)) for frame in frames]
    ends = [len(frame) + index * BUFFER for index, frame in enumerate(frames)]
    completing = [end for end, before in zip(ends, [0, *ends], strict=False) if steps(end) > steps(before)]
    assert list(itertools.accumulate(map(len, session.fed))) == completing
    assert np.array_equal(concatenate(session.fed), run[: completing[-1]])
    assert all(decoded == Decoded((), ()) for decoded in told)


def test_a_restarted_run_keeps_nothing_of_one_stopped_part_way_through_a_step() -> None:
    session = Stepped()
    paired = streaming.Paired(session, Undiarized())
    mlxthread.call(lambda on: paired.decoded(on, np.ones(BUFFER, np.float32)))
    mlxthread.call(paired.reset)
    first = next(samples for samples in range(BUFFER, 32000, BUFFER) if steps(samples) > 0)
    for _ in range(first // BUFFER):
        mlxthread.call(lambda on: paired.decoded(on, np.zeros(BUFFER, np.float32)))
    assert [len(fed) for fed in session.fed] == [first]
    assert not np.any(session.fed[0])


class Worded(Stepped):
    """mlx-audio's session as `Paired` reads it, decoding a word, at the run's start, from each feed: what a tap dates."""

    @override
    def feed(self, samples: Samples) -> list[Any]:
        _ = super().feed(samples)
        word = SimpleNamespace(start=0.0, text="word")
        return [SimpleNamespace(speaker="speaker_0", text="word", tokens=[word])]


def test_a_pair_tapped_in_a_block_left_while_the_mlx_thread_is_held_is_put_back_in_its_turn() -> None:
    # As a block is left once its bound fires part way through a feed: nothing waits on the tap coming off, so nothing
    # that ends the wait can cancel it, and the pair every later test uses is put back once the thread is free.
    paired, inside, let_go = streaming.Paired(Worded(), Undiarized()), threading.Event(), threading.Event()

    def held(_on: OnMLX) -> None:
        inside.set()
        _ = let_go.wait()

    try:
        with tapped(paired) as tap:
            mlxthread.give(held)
            _ = inside.wait()
    finally:
        let_go.set()
    # A step's worth, decoded once the thread is free, by the pair's own session: the tap dates none of it.
    _ = mlxthread.call(lambda on: paired.decoded(on, np.zeros(2 * streaming.RATE, np.float32)))
    assert tap.tokens == []


class Restarting(Stepped):
    """mlx-audio's session as `Paired` reads it, whose restart has the wait for the tap broken off, then waits at `gate`:
    the tap's piece begun and not yet ended as a bound fires."""

    def __init__(self, break_off: Callable[[], None], gate: threading.Event) -> None:
        super().__init__()
        self._break_off, self._gate = break_off, gate

    @override
    def reset(self) -> None:
        self._break_off()
        _ = self._gate.wait()
        super().reset()


def test_a_pair_whose_tap_has_its_wait_broken_off_while_the_tap_goes_on_is_put_back_in_its_turn() -> None:
    # As a block's bound fires while the tap's own piece runs: the piece runs on and puts the tap on after the wait for it
    # has ended, so the tap comes off behind it all the same.
    gate = threading.Event()
    try:
        with broken_off_in_its_wait() as break_off:
            session = Restarting(break_off, gate)
            paired = streaming.Paired(session, Undiarized())
            with pytest.raises(BrokenOff), tapped(paired):
                pass
    finally:
        gate.set()
    assert mlxthread.call(lambda _: paired.session) is session


def test_a_clip_closed_short_of_a_step_fails_rather_than_carrying_its_samples_into_the_next() -> None:
    paired = streaming.Paired(Stepped(), Undiarized())
    mlxthread.call(lambda on: paired.decoded(on, np.ones(BUFFER, np.float32)))
    with pytest.raises(AssertionError, match="ends every clip on a step"):
        mlxthread.call(paired.closed)


# Clips of one LibriVox reader (The Invisible Man, read solo; public domain), 20 to 30 dB down: utterances of 0.8 to 2 s,
# cut from the reading wherever it paused, so a clip can begin or end inside a phrase. One reader is one speaker, the
# first the run heard.
READER = "one_reader_quiet.flac"
# What conversation mode's detector waits out before it closes a clip: the only clips whose barge-in waits on words.
STOP = np.zeros(round(deskdriver.STOP_SECS * streaming.RATE), np.float32)


def test_every_clip_conversation_mode_would_close_has_words_heard_while_it_was_open(
    pair_session: Callable[[str], Session],
) -> None:
    live = Live(pair_session("reader-first-8"))
    heard = [live.spoken(concatenate([samples, STOP])) for samples in fixture_clips(READER)[:8]]
    assert all(clip.open for clip in heard), heard
    assert {said.speaker for clip in heard for said in (*clip.open, *clip.ended.words)} == {0}, heard
    # What the hearings found open, in the order found, is how what it heard whole begins: the model never takes back a word
    # it has given.
    assert all(opens_with(clip.ended.words[0].text, [said.text for said in clip.open]) for clip in heard), heard
    assert heard[0].ended.words[0].text.rstrip(".") == "Door was ajar"


def opens_with(text: str, hearings: list[str]) -> bool:
    """Whether `text` opens with each of `hearings` in turn, each exactly, space for space. A hearing's words are cut from
    the text at a step, which can fall inside a word or between two, and keep nothing of the cut: between two hearings is
    only what a cut leaves out, nothing inside a word, a space or a sentence's end between two."""
    return re.match(r"\W*".join(map(re.escape, hearings)), text) is not None


# Clips 3 to 10 of the reading, each followed by the stop, as conversation mode closes them, heard in two runs of their own:
# 3 to 7, and 7 to 10, so every clip but a run's first follows the clip before it. Their source text: "...and found the
# bottle as he had been directed. But returning with the bottle, he noticed that the bolts of the front door had been shot
# back, that the door was in fact simply on the latch. And with a flash of inspiration he connected this with the
# stranger's room upstairs..." Clip 5 is heard and not asserted: its barge-in falls inside "he noticed that", so the text
# does not say which word opens it.
@pytest.mark.parametrize(
    ("name", "clips", "first"),
    [
        ("reader-3-7", range(3, 8), {3: (0, "and"), 4: (0, "but"), 6: (0, "that"), 7: (0, "simply")}),
        ("reader-7-10", range(7, 11), {7: (0, "simply"), 8: (0, "and"), 9: (0, "he"), 10: (0, "the")}),
    ],
    ids=["3-7", "7-10"],
)
def test_each_clip_opens_on_its_own_first_word_not_the_last_of_the_clip_before(
    pair_session: Callable[[str], Session], name: str, clips: range, first: dict[int, tuple[int, str]]
) -> None:
    live = Live(pair_session(name))
    reading = fixture_clips(READER)
    opened = {
        number: spoken_words(live.spoken(concatenate([reading[number - 1], STOP])).ended.words)[0] for number in clips
    }
    assert {number: opened[number] for number in first} == first


# A woman coughing three times ("Woman coughing three times.wav", Ashe (OwlStorm on Freesound), CC0, from Wikimedia
# Commons), and 3 s of a computer keyboard typed on ("Computer keyboard.ogg", russiandoll, public domain, from Wikimedia
# Commons, from 1.5 s in), each made mono at 16 kHz.
NOT_SPEECH = [*fixture_clips("cough.flac"), *fixture_clips("keyboard_typing.flac")]


def test_a_clip_with_no_speech_in_it_has_no_words_so_it_cuts_nothing(pair_session: Callable[[str], Session]) -> None:
    # What a clip conversation mode opens can hold with nobody speaking: the room, a hiss, a tap on the desk, a cough,
    # the keyboard.
    noise = np.random.default_rng(0).standard_normal(2 * streaming.RATE).astype(np.float32)
    clicks = np.where(np.arange(2 * streaming.RATE) % 4_000 == 0, 0.8, 0.0).astype(np.float32)
    clips = [np.zeros(2 * streaming.RATE, np.float32), noise * 0.01, noise * 0.056, clicks, *NOT_SPEECH]
    live = Live(pair_session("no-speech"))
    assert [(clip.open, clip.ended.words) for clip in map(live.spoken, clips)] == [((), ())] * len(clips)


AMI = "two_speakers_ami.flac"
# Clips of two women, each speaking alone, in the order they spoke: AMI Meeting Corpus ES2004a, mixed headsets, speakers
# FEE013 and FEE016 (CC BY 4.0, University of Edinburgh). Each clip's speaker is the one the transformers path diarizing on
# the CPU gave it, which every word's speaker matched over all 16 clips, the run started at five phases of the grid
# (promptctl-voice-i15t.qg8.5yl).
SPEAKERS = [{0}, {0}, {0}, {1}, {0}, {0}]
# A clip where one person speaks closes their stream alone: one made from gate history carried across the close before it
# would show here. In clips 4 and 5 the diarizer also marks, for a moment, a speaker who decodes no word.
CLOSED = [{0}, {0}, {0}, {0, 1}, {0, 2}, {0}]


def each_word_is_its_speakers(run: Session, clips: int) -> None:
    """The first `clips` of the two women heard as a run's start: a run's start is fed as the whole run's is, so it decides as
    the whole did. A later stretch alone does not: with less of each voice heard, both paths take both speakers to be
    speaking in clip 15, and both speakers' streams say it."""
    live = Live(run)
    ended = [clip.ended for clip in map(live.spoken, fixture_clips(AMI)[:clips])]
    assert [{said.speaker for said in clip.words} for clip in ended] == SPEAKERS[:clips]
    assert [clip.closed.speakers for clip in ended] == CLOSED[:clips]


def test_each_word_is_the_speaker_who_said_it_and_each_clip_closes_its_own_speakers_streams(
    pair_session: Callable[[str], Session],
) -> None:
    each_word_is_its_speakers(pair_session("ami-6"), 6)


@pytest.mark.outside
@pytest.mark.weights("streaming")
def test_each_word_is_the_speaker_who_said_it_and_each_clip_closes_its_own_speakers_streams_on_the_real_pair(
    real: Callable[[], Session],
) -> None:
    # The adapter's part of the claim, what no recording can hold: a second speaker numbered and a clip closing both their
    # streams, which the fourth clip has. Four clips are 9.8 s of the six's 19.4 s, about half of the 32.5 s the six cost the
    # real pair on a CI runner; the six are held on their recording above.
    each_word_is_its_speakers(real(), 4)


# Who says each clip of two_speakers_ami.flac that these cases hear.
WOMAN = {1: "FEE013", 2: "FEE013", 3: "FEE013", 4: "FEE016", 12: "FEE016"}


def spoken_alone(live: Live, alone: tuple[int, ...]) -> None:
    """Each woman of `alone` heard alone first, a clip of her own, closed as conversation mode closes it."""
    clips = fixture_clips(AMI)
    for number in alone:
        _ = live.spoken(concatenate([clips[number - 1], STOP]))


def spoken_joined(live: Live, joined: tuple[int, int]) -> tuple[Ended, int]:
    """One clip of a turn of each of `joined`, one after the other: what the clip came to, and how many samples the first
    turn is."""
    clips = fixture_clips(AMI)
    first, second = clips[joined[0] - 1], clips[joined[1] - 1]
    return live.spoken(concatenate([first, second, STOP])).ended, len(first)


def each_persons_words(whole: Ended, alone: tuple[int, ...], joined: tuple[int, int]) -> list[int]:
    """hands gives each person's words as theirs, each the speaker numbered by when the run first heard her, in the order
    each was first heard in the clip: the speakers it gave, asserted."""
    arrived = list(dict.fromkeys(WOMAN[number] for number in alone))
    speakers = [arrived.index(WOMAN[number]) for number in joined]
    assert [said.speaker for said in whole.words] == speakers, whole.words
    return speakers


# Each woman heard alone first, then one clip of a turn of each, joined. One more clip of FEE013 before FEE016's first
# is what gives each her own in 12 then 3 (the next test).
TWO_PEOPLE = pytest.mark.parametrize(
    ("name", "alone", "joined"),
    [("ami-known-once", (1, 4), (3, 12)), ("ami-known-twice", (1, 2, 4), (12, 3))],
    ids=["known-once", "known-twice"],
)


@TWO_PEOPLE
def test_two_people_in_one_clip_come_out_as_each_persons_words(
    pair_session: Callable[[str], Dated], name: str, alone: tuple[int, ...], joined: tuple[int, int]
) -> None:
    # Decided on when each word starts, not on its text, which is about 20% wrong on AMI.
    run = pair_session(name)
    live = Live(run)
    spoken_alone(live, alone)
    opened, heard = live.fed.samples, len(run.tokens)
    whole, first = spoken_joined(live, joined)
    speakers = each_persons_words(whole, alone, joined)
    boundary = seconds(opened + first)
    words = [(speaker, start) for speaker, start, text in run.tokens[heard:] if any(map(str.isalnum, text))]
    # Each person's words start in their own stretch of the clip, and nobody else's do. mlx-audio dates a word from the
    # chunk the encoder was pushed, and the encoder may still hold up to a chunk of the feed before it, so a word's start
    # is late by as much as a chunk, never early: the first person's last word, said at the end of her stretch, can be
    # dated past it, and the second's first cannot be dated before it.
    late = seconds(CHUNK * MEL_HOP)
    assert {speaker for speaker, _ in words} == set(speakers), words
    assert [
        (speaker, start)
        for speaker, start in words
        if not (start < boundary + late if speaker == speakers[0] else boundary <= start)
    ] == [], (boundary, words)


def test_a_newcomer_first_in_a_clip_after_one_of_the_voice_the_run_knows_is_given_that_voice_s_speaker(
    pair_session: Callable[[str], Session],
) -> None:
    # The miss docs/features.md states ("Who said each word"), pinned so that a change to it fails here and the claim is
    # measured again: after FEE013's clip 1 and FEE016's clip 4, 12 then 3 gives FEE016's words, heard first, FEE013's
    # speaker. What becomes of FEE013's few words after them differs between Metal and MLX's CPU.
    live = Live(pair_session("ami-newcomer"))
    clips = fixture_clips(AMI)
    for number in (1, 4):
        _ = live.spoken(concatenate([clips[number - 1], STOP]))
    whole = live.spoken(concatenate([clips[12 - 1], clips[3 - 1], STOP])).ended
    assert whole.words[0].speaker == 0, whole.words


def keeps_its_last_word(run: Session) -> None:
    # Clip 15 of the reading, "There was no answer.", runs to its last sample, and its length is the worst phase of the
    # grid: the step that commits the chunk holding its last sample commits nothing past it, so a silence one step
    # shorter leaves "answer" undecoded at the close, and it comes out in the next clip, "It was as he expected."
    first, second = fixture_clips(READER)[14:16]
    holding_last = ((len(first) - 1 + streaming.N_FFT // 2) // MEL_HOP // CHUNK + 1) * CHUNK
    assert STEP * steps(through(len(first))) == holding_last
    live = Live(run)
    words = [spoken_words(clip.ended.words) for clip in (live.spoken(first), live.spoken(second))]
    assert (words[0][-1], words[1][0]) == ((0, "answer"), (0, "it")), words


def test_a_clip_whose_last_chunk_is_committed_by_the_last_step_of_its_silence_keeps_its_last_word(
    pair_session: Callable[[str], Session],
) -> None:
    keeps_its_last_word(pair_session("reader-last-chunk"))


@pytest.mark.outside
@pytest.mark.weights("streaming")
def test_a_clip_whose_last_chunk_is_committed_by_the_last_step_of_its_silence_keeps_its_last_word_on_the_real_pair(
    real: Callable[[], Session],
) -> None:
    keeps_its_last_word(real())


# Six turns of TS3003's four people, AMI Meeting Corpus (Mix-Headset; CC BY 4.0, University of Edinburgh), each from 0.1 s
# before its first word to deskdriver.STOP_SECS past its last, a silence nobody sounds in by AMI's manual word-level
# transcripts, which give each turn's words. scripts/measure-hangover.py measures every such turn of the sixteen test
# meetings; these six it found ending right at a hangover of 0 chunks and not at 3. They stay together: with less of each voice heard
# before them, the diarizer gives one person two numbers (promptctl-voice-i15t.qg8.2d2).
TURNS = "turns_ending_in_silence.flac"
# Each turn's first and last word, in seconds of its meeting, its person, and its words.
KNOWN = [
    (826.98, 828.96, "Yeah uh yeah"),  # TS3003b, B
    (920.09, 924.32, "So that brings us to the discussion about our concepts"),  # TS3003c, A
    (926.95, 927.81, "Mm"),  # TS3003c, A
    (1189.47, 1191.37, "It's a bit higher percentage but"),  # TS3003c, C
    (1157.62, 1159.08, "And we put uh"),  # TS3003d, A
    (1446.94, 1448.52, "I'm glad we could make a bit"),  # TS3003d, A
]


@pytest.mark.parametrize("shape", SHAPES)
def test_a_turn_that_ends_in_silence_ends_on_its_last_words_and_only_its_speaker_says_them(
    pair_session: Callable[[str], Session], shape: str
) -> None:
    # The hangover decides how a clip's last words come out. At 3 chunks, four of these end otherwise in this run: "yeah" alone,
    # "concept", "but uh", "bit better", and in conversation mode a second speaker says "But it breaks." after the first.
    live = Live(pair_session(f"turns-{shape}"))
    # Each fixture clip opens LEAD before its turn's first word.
    clips = [
        turn(samples, LEAD, LEAD + end - start, SHAPES[shape])
        for samples, (start, end, _) in zip(fixture_clips(TURNS), KNOWN, strict=True)
    ]
    heard = [spoken_words(live.spoken(clip).ended.words) for clip in clips]
    # Its last two words, or the one of the turn that has one.
    ends = [(len({speaker for speaker, _ in words}), [word for _, word in words][-2:]) for words in heard]
    assert ends == [(1, re.findall(r"[\w']+", known.lower())[-2:]) for _, _, known in KNOWN], heard


@pytest.mark.outside
@pytest.mark.weights("streaming")
def test_the_diarizer_commits_on_exactly_the_feeds_steps_names(paired: streaming.Paired) -> None:
    # `steps` is hands' account of when the diarizer commits, worked out from the cut `streaming.diarizer` checks as it
    # loads; this holds it to the diarizer's own count of the frames it committed, fed a buffer at a time, each on the MLX
    # thread: the diarizer the pair's session was made with, at its preset, committing a step's STEP mel frames at each
    # step, its 10 ms frames before it subsamples them.
    model = paired.diarizer
    audio = concatenate(fixture_clips(READER)[:4])
    state = mlxthread.call(lambda _: model.init_streaming_state())
    committed = list[int]()
    for start in range(0, len(audio), BUFFER):
        buffer = audio[start : start + BUFFER]
        state = mlxthread.call(lambda _, buffer=buffer, state=state: model.feed(buffer, state)[1])
        committed.append(state.frames_processed)
    ends = [min(start + BUFFER, len(audio)) for start in range(0, len(audio), BUFFER)]
    assert committed == [steps(end) * STEP for end in ends]
    assert steps(len(audio)) > 5


@pytest.mark.outside
@pytest.mark.weights("streaming")
def test_the_real_pair_keeps_no_more_of_what_it_frees_than_a_run_bounds_it_to(paired: streaming.Paired) -> None:
    # The longest take, which with no bound grew MLX's cache to 4.8 GB over the takes and the process past a CI runner's
    # 7 GB, heard under the bound the run sets as it starts (conftest's pytest_configure). MLX trims the cache to the bound
    # as it next allocates, so it can stand past the bound by what was freed since: under twice the bound tells a bounded
    # cache from that unbounded one. Its first 20 s: with no bound the cache passed twice the bound there, at 2.8 GB, and
    # not at 15 s, at 1.5 GB (measured on a Mac, the cache cleared before each length); the whole take is 26 s.
    _ = Live(paired).spoken(echoscore.desk(echoscore.recorded(echoes.LONG_AND_SLOW))[: 20 * streaming.RATE])
    assert mlxthread.call(memory.mlx_held)["mlx_cache_mb"] < footprint.megabytes(2 * memory.CACHE_LIMIT)


# The longest from a person's first word over hands to the barge-in, while the clip is open: the recognizer's first words of
# them, a chunk and a step of the diarizer's after they are said. Measured on the recorded takes through the desk's
# canceller: 1.68 s over a reply's opening, 1.44 s over its middle, 0.7 to 1.2 s elsewhere.
CUT_SECONDS = 2.0

# The earliest the person who cuts hands off can be first heard in a clip opened LEAD before their first word: the
# diarizer marks a speaker in encoder frames, which fall on the run's grid, not the clip's, so up to a frame early.
# hands' own voice, playing as the clip opens, is first heard at its start.
THEIRS = LEAD - streaming.FRAME / streaming.RATE


# Outside for the canceller's model: the take is heard as the desk hears it, and its recording holds the audio it was made
# from, so a canceller that cleans a take otherwise fails it until it is made again.
@pytest.mark.outside
@pytest.mark.parametrize(
    "fixture",
    [fixture for fixture in echoscore.TAKES if echoes.person(fixture)],
    ids=lambda fixture: fixture.name,
)
def test_a_person_over_hands_cuts_it_off_within_two_seconds_of_each_line_they_say_or_has_it_heard_whole_as_their_clip_closes(
    pair_session: Callable[[str], Session], fixture: Path
) -> None:
    live = Live(pair_session(f"over-hands-{fixture.stem}"))
    recorded = echoscore.recorded(fixture)
    heard = echoscore.desk(recorded)
    ends = [*[line.start - 0.3 for line in recorded.person[1:]], len(heard) / streaming.RATE]
    for line, end in zip(recorded.person, ends, strict=True):
        # Each line its own clip, from LEAD before its first word to three seconds past it, as a voice-opened turn is.
        first, last = round((line.start - LEAD) * streaming.RATE), round(min(end, line.start + 3.0) * streaming.RATE)
        clip = live.spoken(heard[first:last])
        match clip.barge_ins:
            case [(asked, first_heard), *_]:
                # Cut by a speaker first heard in their line, not before it as hands' own voice playing as the clip opens
                # is, and soon enough: the diarizer numbers speakers in the order heard, so when the one who cut was first
                # heard is what says it was the person.
                assert (first_heard >= THEIRS, asked - LEAD <= CUT_SECONDS) == (True, True), (
                    fixture.name,
                    line,
                    clip.barge_ins,
                )
            case _:
                # A short word the recognizer holds until the clip closes comes out as the clip closes, whole: the
                # transcriber hears it too, and the clip owner barges in on its words.
                assert clip.ended.words, (fixture.name, line)


# How far into the person's speech the real pair hears a take: on this one, four words, the last dated inside the feed and past
# the person's first, where the whole take's 12 are a 14.7 s feed (measured on a Mac).
PAST_ONSET = 2.0


# The harness that scores a chain (tests/echoscore.py), held to the real pair it hears through: the tokens it dates words
# by are mlx-audio's, read below hands' session, so they are the pair's own on any take. Held on the shortest take with a
# person to hear, through PAST_ONSET of the person; what the pair dates on every take, whole, is held on its recordings, below.
# On a runner the whole take cost the real pair 34 s, with its module's setup more than a streaming job holds.
@pytest.mark.outside
@pytest.mark.weights("streaming")
def test_the_real_pair_hears_a_take_with_each_word_dated_by_its_own_token_inside_it(
    real: Callable[[], Dated],
) -> None:
    take = echoscore.recorded(echoes.NO_ECHO_SAME_WORDS)
    # Raises where a word is dated past the clip: a run not begun anew.
    heard = echoscore.fed(
        real(), echoscore.raw(take)[: int((take.double_talk_onset + PAST_ONSET) * streaming.RATE)]
    ).words
    assert heard, f"{take.name}: the pair decoded nothing"
    # Dated by its own token and not all at the close, and heard on into where the person speaks.
    assert len({word.start for word in heard}) > len(heard) // 2
    assert heard[-1].start > take.double_talk_onset


# The control a chain's leak is read against, the microphone as it captured, on every take: the pair hears it on into where
# the person speaks, or past the middle of a take with no one, each word dated by its own token, and hears hands' own words
# only out of the speaker.
@pytest.mark.parametrize("fixture", echoscore.TAKES, ids=lambda fixture: fixture.name)
def test_the_pair_hears_a_raw_take_each_word_dated_inside_it_and_hands_own_words_only_out_of_the_speaker(
    pair_session: Callable[[str], Dated], fixture: Path
) -> None:
    take = echoscore.recorded(fixture)
    # Raises where a word is dated past the clip: a run not begun anew.
    heard = echoscore.fed(pair_session(f"raw-{fixture.stem}"), echoscore.raw(take)).words
    assert heard, f"{take.name}: the pair decoded nothing"
    assert len({word.start for word in heard}) > len(heard) // 2
    assert heard[-1].start > (take.double_talk_onset if take.person else len(take.reference) / echoscore.RATE / 2)
    # Measured on the twelve takes: 8 to 80 of hands' words heard out of the speaker, and none of them in headphones.
    leaked = echoscore.judged(take, heard)[1]
    assert bool(leaked) == (fixture in echoscore.SPEAKER), (take.name, leaked)
