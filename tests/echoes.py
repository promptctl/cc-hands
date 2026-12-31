"""hands' own voice through the room and a person over it, recorded at the desk for promptctl-voice-i15t.99s.zoj, and
what hands played as each was recorded.

hands_cancelled_and_another.flac is the desk heard through hands' echo canceller (scripts/record-double-talk.py): its
channels as heard after the canceller, as captured before it, and the canceller's reference; three of hands' sentences
in 'charles', and 'alba' saying two lines over them that repeat hands' words where hands says them. Its .json keeps
which sentence each 10 ms was matched with, so what hands played over it is known, not read off.
hands_no_echo_and_another.flac is the same take with hands' voice in no speaker, as in headphones: the canceller was told
it, and the microphone heard only the second voice and the room. hands_over_an_opening.flac and
hands_no_echo_over_an_opening.flac are another script's two takes the same two ways: a reply hands says alone, a 4 s
pause, and 'alba' cutting into the next reply as it opens.

The takes of promptctl-voice-i15t.65f.gp1 are the same two ways again where a person and hands meet otherwise:
hands_and_the_same_words and hands_no_echo_and_the_same_words ('alba' saying words of hands' as hands says them),
hands_and_short_words and hands_no_echo_and_short_words ('alba' saying "No.", "Stop." and "Yes." over hands),
hands_in_two_voices and hands_no_echo_in_two_voices (hands' replies in 'charles' and 'marius'). hands_long_and_slow.flac is
two long sentences of hands' with no one speaking, and hands_then_a_person_alone.flac a reply and then 'alba' alone, at
the desk with the speaker up. Each .json also names the voice of each of hands' sentences."""

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import cast

import numpy as np
from speech import audio

from hands.core.playback import Own
from hands.sessions.wide import begun
from hands.virtualclock import VirtualClock
from hands.voice.clips import RATE, SLOT, Playhead, Reference, ReferenceFrames, Sound, Synthesis, buffer
from hands.voice.echo import EchoCanceller

# hands' eight sentences, as its TTS was given them: read back off the recordings one sentence at a time, the names as
# hands' vocabulary spells them.
READ = (
    "Hands here. Starting houdini-mcp and opening macklebox now.",
    "Phosphene finished its render, and the build is green.",
    "I can hear you. Say the next step when you are ready.",
    "The diarizer reports one speaker in this hold.",
    "Checking the speech models before we continue with the release.",
    "Turn ended, sending the words to the brain now.",
    "Would you like me to read the summary aloud?",
    "That is everything for this run. Thank you.",
)


def reference_frames(onsets: tuple[float, ...], stopped: float, start: float, seconds: float) -> ReferenceFrames:
    """What the speaker played over `seconds` of a recording from `start`, one reference for each 10 ms: each of hands'
    sentences, a synthesis of its own, from its onset in `onsets` to the next one's, and nothing once the play stopped at
    `stopped`."""
    said = tuple(Synthesis("charles", text, begun(VirtualClock()), line=Own(text)) for text in READ)

    def at(moment: float) -> Reference | None:
        playing = tuple(
            Playhead(synthesis, moment - onset)
            for onset, end, synthesis in zip(onsets, [*onsets[1:], stopped], said, strict=False)
            if onset <= moment < end
        )
        return Reference(bytes(2 * SLOT), RATE, 1, playing) if playing else None

    return tuple(at(start + slot * SLOT / RATE) for slot in range(round(seconds * RATE / SLOT)))


CANCELLED = Path(__file__).parent / "fixtures" / "hands_cancelled_and_another"
NO_ECHO = Path(__file__).parent / "fixtures" / "hands_no_echo_and_another"
OPENING = Path(__file__).parent / "fixtures" / "hands_over_an_opening"
NO_ECHO_OPENING = Path(__file__).parent / "fixtures" / "hands_no_echo_over_an_opening"
# What a person and hands do at the desk beyond those: a person saying words hands is saying, a short "no", "stop" or "yes"
# over hands, hands in two voices, hands' long and slow sentences with no one speaking, and a person alone after hands.
# Each but the last two is recorded at the desk and again in headphones.
SAME_WORDS = Path(__file__).parent / "fixtures" / "hands_and_the_same_words"
NO_ECHO_SAME_WORDS = Path(__file__).parent / "fixtures" / "hands_no_echo_and_the_same_words"
SHORT_WORDS = Path(__file__).parent / "fixtures" / "hands_and_short_words"
NO_ECHO_SHORT_WORDS = Path(__file__).parent / "fixtures" / "hands_no_echo_and_short_words"
TWO_VOICES = Path(__file__).parent / "fixtures" / "hands_in_two_voices"
NO_ECHO_TWO_VOICES = Path(__file__).parent / "fixtures" / "hands_no_echo_in_two_voices"
LONG_AND_SLOW = Path(__file__).parent / "fixtures" / "hands_long_and_slow"
PERSON_ALONE = Path(__file__).parent / "fixtures" / "hands_then_a_person_alone"
# The second voice's lines on hands_cancelled_and_another.flac, "the build is" and "Say the next step" said where hands
# says them.
OVER_CANCELLED = ("No, the build is broken.", "Say the next step again.")


@dataclass(frozen=True)
class Line:
    """A line the person said, `text` as the TTS was given it, from `start` seconds into the take."""

    text: str
    start: float


def person(fixture: Path) -> tuple[Line, ...]:
    """The person's lines in the take of scripts/record-double-talk.py at `fixture`, in the order said: read from its
    .json alone, so a test parametrized on them decodes no audio as it is collected. [LAW:parse-dont-validate] a line that
    is not a text and a start is refused here, where the take is read."""
    read: object = json.loads(fixture.with_suffix(".json").read_text())
    match _mapping(read):
        case {"other": [*lines]}:
            return tuple(map(_line, lines))
        case _:
            raise ValueError(f"{fixture.name}.json holds no list of the person's lines under 'other'")


def _line(read: object) -> Line:
    match _mapping(read):
        # A bool is an int to Python, and no start in seconds.
        case {"text": str(text), "start": float(start) | int(start)} if not isinstance(start, bool):
            return Line(text, float(start))
        case _:
            raise ValueError(f"a person's line is a text and a start in seconds, not {read!r}")


def _mapping(read: object) -> Mapping[str, object]:
    # A mapping pattern checks its subject is a mapping as it matches: this only names the type it checks for, which
    # pyrefly cannot match an `object` against.
    return cast(Mapping[str, object], read)


def onset(lines: Iterable[Line]) -> float:
    """[LAW:one-source-of-truth] when the person first speaks, in seconds: infinity where they never do."""
    return min((line.start for line in lines), default=float("inf"))


def double_talk_onset(fixture: Path) -> float:
    """When the second voice first speaks on a take of scripts/record-double-talk.py, in seconds."""
    return onset(person(fixture))


def take(fixture: Path) -> tuple[np.ndarray, np.ndarray, tuple[tuple[Playhead, ...], ...]]:
    """A take of scripts/record-double-talk.py as the microphone captured it and as the speaker played it, and the
    playheads of hands' sentence over each 10 ms of it."""
    described = json.loads(fixture.with_suffix(".json").read_text())
    said = tuple(
        Synthesis(voice, text, begun(VirtualClock()), line=Own(text))
        for text, voice in zip(cast(list[str], described["hands"]), described["voices"], strict=True)
    )
    samples, _ = audio(fixture.with_suffix(".flac"))
    playheads = tuple(
        () if slot is None else (Playhead(said[int(slot[0])], float(slot[1])),) for slot in described["reference"]
    )
    return samples[: len(playheads) * SLOT, 1], samples[: len(playheads) * SLOT, 2], playheads


def replayed(
    capture: np.ndarray, reference: np.ndarray, playheads: tuple[tuple[Playhead, ...], ...]
) -> Sound:
    """The microphone `capture` again through a fresh echo canceller, told the
    speaker's `reference` with its `playheads` a microphone buffer at a time ahead of each buffer heard, as the desk's two
    devices give them."""
    canceller = EchoCanceller()
    size = buffer(RATE)
    length = min(len(capture), len(reference)) // size * size
    audio, raw = bytearray(), bytearray()
    references = list[Reference | None]()
    # The recorded pair has no device timestamps. Preserve its natural acoustic delay.
    # Drain the last delayed speech exactly as callbacks continue after the speaker stops.
    offset = 0
    while len(audio) < 2 * length:
        end = offset + size
        playing = chain.from_iterable(playheads[offset // SLOT : end // SLOT])
        timestamp = offset / RATE
        speaker = reference[offset:end].tobytes().ljust(2 * size, b"\0")
        mic = capture[offset:end].tobytes().ljust(2 * size, b"\0")
        canceller.add_reference(speaker, RATE, 1, tuple(dict.fromkeys(playing)), timestamp)
        cancelled = canceller.cancel(mic, RATE, 1, timestamp)
        assert cancelled is not None
        skip = max(0, round(-cancelled.at * RATE))
        audio += cancelled.audio[2 * skip :]
        raw += cancelled.capture[2 * skip :]
        references += cancelled.reference[skip // SLOT :]
        offset = end
    return Sound(bytes(audio[: 2 * length]), bytes(raw[: 2 * length]), tuple(references[: length // SLOT]))
