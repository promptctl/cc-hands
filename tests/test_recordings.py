"""A recording serves the real pair's answers to the run it was made from, and names itself when the run is another."""

import contextlib
import dataclasses

import numpy as np
import pytest
import recordings

from hands.voice import hub, mlxthread, streaming
from hands.voice.mlxthread import OnMLX
from hands.voice.streaming import Active, Closed, Decoded, Said, Samples


class Pair:
    """A pair that decodes a word on the feed that takes the run to 300 samples and another to 600, dating a token of each,
    and closes on the last."""

    def __init__(self) -> None:
        self.total = 0
        self.tokens: list[recordings.Token] = []

    def decoded(self, on: OnMLX, samples: Samples) -> Decoded:
        self.total += len(samples)
        match self.total:
            case 300:
                self.tokens += [(0, 0.01, "hel"), (0, 0.015, "lo")]
                return Decoded((Said(0, "hello"),), (Active(0, 3),))
            case 600:
                self.tokens += [(1, 0.035, " there")]
                return Decoded((Said(1, " there"),), ())
            case _:
                return Decoded((), ())

    def closed(self, on: OnMLX) -> Closed:
        return Closed(frozenset({0, 1}), (Said(1, "."),))


def audio(length: int, level: float = 0.5) -> Samples:
    return np.full(length, level, np.float32)


def made() -> recordings.Recording:
    """The recording of a run fed 600 samples in 100s, then 100 more, then closed."""
    recorder = recordings.Recorder(Pair())
    for _ in range(6):
        mlxthread.call(lambda on: recorder.decoded(on, audio(100)))
    mlxthread.call(lambda on: recorder.decoded(on, audio(100)))
    mlxthread.call(recorder.closed)
    return recorder.recording()


def test_a_recording_serves_the_run_it_was_made_from_as_the_pair_answered_it() -> None:
    replay = recordings.Replay("run", made())
    answers = [mlxthread.call(lambda on: replay.decoded(on, audio(100))) for _ in range(7)]
    assert [(a.words, a.active) for a in answers if a.words or a.active] == [
        ((Said(0, "hello"),), (Active(0, 3),)),
        ((Said(1, " there"),), ()),
    ]
    assert mlxthread.call(replay.closed) == Closed(frozenset({0, 1}), (Said(1, "."),))


def test_a_recording_serves_the_tokens_dated_in_each_feed_as_the_run_reaches_it() -> None:
    replay = recordings.Replay("run", made())
    mlxthread.call(lambda on: replay.decoded(on, audio(300)))
    assert replay.tokens == [(0, 0.01, "hel"), (0, 0.015, "lo")]
    mlxthread.call(lambda on: replay.decoded(on, audio(300)))
    assert replay.tokens == [(0, 0.01, "hel"), (0, 0.015, "lo"), (1, 0.035, " there")]


def test_a_recording_made_under_another_key_than_the_trees_fails_naming_it_what_moved_and_how_to_make_it_again() -> (
    None
):
    moved = dataclasses.replace(made(), key=(*recordings.key()[:-1], "hangover_chunks 9"))
    with pytest.raises(
        AssertionError,
        match=rf"'the-run'.*\['hangover_chunks 9'\].*\['{recordings.key()[-1]}'\].*{recordings.MAKE_AGAIN}",
    ):
        recordings.Replay("the-run", moved)


def test_the_key_holds_the_pairs_pins_the_versions_that_run_it_and_the_settings_its_session_is_made_with() -> None:
    lines = recordings.key()
    assert [line for line in lines if " at " in line] == [pin.what for pin in hub.GROUPS["streaming"]]
    assert [line.split()[0] for line in lines if line.split()[0] in recordings.RUN_BY] == list(recordings.RUN_BY)
    assert f"hangover_chunks {streaming.HANGOVER_CHUNKS}" in lines


def test_a_recording_kept_as_text_is_served_as_it_was_made() -> None:
    kept = made()
    assert recordings.Recording.parsed(kept.text()) == kept


def test_a_run_fed_up_to_a_point_is_served_the_recording_up_to_it() -> None:
    replay = recordings.Replay("run", made())
    assert mlxthread.call(lambda on: replay.decoded(on, audio(300))).words == (Said(0, "hello"),)


def test_a_run_fed_other_audio_than_the_recording_was_made_from_fails_at_the_close_naming_it() -> None:
    replay = recordings.Replay("the-run", made())
    for _ in range(7):
        mlxthread.call(lambda on: replay.decoded(on, audio(100, level=0.25)))
    with pytest.raises(AssertionError, match=r"'the-run'.*audio fed up to the close"):
        mlxthread.call(replay.closed)


@pytest.mark.parametrize(
    ("moved", "served"), [(recordings.DRIFT, True), (recordings.DRIFT + 1, False)], ids=["within", "past"]
)
def test_audio_moved_by_a_cancellers_float_drift_is_the_audio_recorded_and_moved_past_it_is_not(
    moved: int, served: bool
) -> None:
    replay = recordings.Replay("the-run", made())
    for _ in range(7):
        mlxthread.call(lambda on: replay.decoded(on, audio(100, level=0.5 + moved / 32768)))
    closing = contextlib.nullcontext() if served else pytest.raises(AssertionError, match=r"moved by 33 16-bit steps")
    with closing:
        mlxthread.call(replay.closed)


def test_a_run_fed_in_other_feeds_than_the_recording_was_made_from_fails_naming_it() -> None:
    replay = recordings.Replay("the-run", made())
    with pytest.raises(AssertionError, match=r"'the-run'.*decode recorded at 300 before it"):
        mlxthread.call(lambda on: replay.decoded(on, audio(350)))


def test_a_run_fed_past_the_end_of_the_recording_fails_naming_it() -> None:
    replay = recordings.Replay("the-run", made())
    for _ in range(7):
        mlxthread.call(lambda on: replay.decoded(on, audio(100)))
    with pytest.raises(AssertionError, match=r"'the-run'.*recording ends at 700"):
        mlxthread.call(lambda on: replay.decoded(on, audio(1)))


def test_a_run_closed_elsewhere_than_the_recording_was_fails_naming_it() -> None:
    replay = recordings.Replay("the-run", made())
    mlxthread.call(lambda on: replay.decoded(on, audio(100)))
    with pytest.raises(AssertionError, match=r"'the-run'.*closes at 100 samples, the recording at 700"):
        mlxthread.call(replay.closed)
