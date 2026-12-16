"""Where playback is: the reading on the speaker, how far it has played, and where earlier readings were cut off.

The user barges in often, to ask which file or to answer something else, so every interrupted reading must be resumable.
Where it stopped lives here, in the daemon, never in the model's memory: a model asked to go back paraphrases what it
remembers, and the user hears a different reading than the one they cut off.

A reading is the run of sentences handed to the speaker since it last stopped speaking: a reply, a line said as written, or
both back to back. A position is what the TTS service hands the speaker as one: a sentence of a reply, or a line said as
written, whole. pocket-tts reports no word timings, so there is nothing finer, and "where it stopped" is the one that was
playing, said again from its start.

Each position knows whose it is: a sentence of the brain's own words, or a line hands says as written, which the brain
is told of by its label and never by its text. [LAW:types-are-the-program] whose a line is is its type, so nothing that
tells the brain of a line can quote one it did not write.
"""

from collections.abc import Iterable
from dataclasses import dataclass, field, replace

from hands.core.place import ReadbackReceipt, ReplyTo, SelectionReceipt
from hands.core.summarytree import asked_in

# How many cut-off readings are kept to go back to. Each barge-in that is never resumed leaves one, so the stack is
# bounded by the user's own barging in, and past this the oldest goes: nobody goes back nine readings by voice.
BOOKMARKS = 8


@dataclass(frozen=True)
class Own:
    """A sentence of the brain's own words, as the TTS service made it of the model's text."""

    text: str


@dataclass(frozen=True)
class Labelled:
    """A line hands says as written, and what the brain is told it by: `label`, never `text`, which the brain did not write."""

    text: str
    label: str
    receipt: ReadbackReceipt | None = field(default=None, compare=False, repr=False)
    # A sample's identity is part of the words being replayed, even after the chosen voice changes.
    sample_voice: str | None = field(default=None, kw_only=True)


Line = Own | Labelled


def recording(line: Line) -> Line:
    # [LAW:types-are-the-program] A recording can finish listing choices. Only a fresh review of a
    # draft or pending question can make an action available, even when its words haven't changed.
    if isinstance(line, Labelled) and line.receipt is not None and not isinstance(line.receipt, SelectionReceipt):
        return replace(line, receipt=None)
    return line


@dataclass(frozen=True)
class Asked:
    """Words of hands' that put something to the user, to answer: a choice, a decision to confirm, or a question."""

    text: str


def asks(said: Labelled | tuple[Own, ...]) -> Asked | None:
    """What `said` puts to the user, if anything: a line hands says as written, alone, or the brain's reply as said so far.

    [LAW:single-enforcer] the one rule for whether hands' words ask the user something. A readback whose audible end makes
    a choice or proposed action available asks by its receipt, whatever its words: "Docs asks: may it run make check? Say
    yes or no." asks, though no sentence of it is put to the listener. Any other words ask where `asked_in` finds a
    question in them, and the brain's are read as the whole reply it has said so far, the text `asked_in` was made to read:
    "Should I push? Once you say so I will open the PR." asks by its first sentence, which its last alone would not."""
    match said:
        case Labelled(text=text, receipt=ReadbackReceipt() as receipt) if not isinstance(receipt, SelectionReceipt):
            return Asked(text)
        case Labelled(text=text):
            asked = asked_in(text)
        case tuple():
            asked = asked_in(" ".join(own.text for own in said))
    return Asked(" ".join(asked)) if asked else None


def hands_says(text: str, *, sample_voice: str | None = None) -> Labelled:
    """A short line in hands' own words, with nothing in it to keep from the brain: told by what it says."""
    return Labelled(text, f'hands saying "{text}"', sample_voice=sample_voice)


def as_told(lines: Iterable[Line]) -> str:
    """The lines as the brain is told them: each run of its own words quoted, and each line hands said as written by its
    label. [LAW:single-enforcer] the one place a line is put into words for the brain."""
    parts: list[str] = []
    run: list[str] = []
    for line in lines:
        match line:
            case Own(text=text):
                run.append(text)
            case Labelled(label=label):
                parts.extend(_quoted(run))
                run = []
                parts.append(label)
    parts.extend(_quoted(run))
    return ", then ".join(parts)


def _quoted(run: list[str]) -> list[str]:
    # Words that are all space say nothing, so are told as nothing.
    words = " ".join(" ".join(text.split()) for text in run if text.strip())
    return [f'"{words}"'] if words else []


@dataclass(frozen=True)
class Bookmark:
    """A reading that was cut off, and the line that was playing when it was."""

    lines: tuple[Line, ...]
    at: int
    # Playback order at the interruption. Completing a later sentence leaves this order intact.
    cut: int = field(default=0, compare=False)


type InterruptedReadings = dict[ReplyTo | None, Bookmark]


@dataclass(frozen=True)
class Playback:
    """The latest reading, how many of its lines have finished playing, the lines of it hands has yet to hand
    the speaker, and the readings cut off.

    A reading every line of which has played is over, and the next line handed starts a new one. `pressed_on`
    is the reading the user's latest barge-in found, cut off or played to its end: what "say that again" says, whatever
    the model said before asking for it. `stopped` is that reading when the barge-in cut it off, kept apart from the
    earlier ones because going back is going back from it, to the reading before.
    """

    reading: tuple[Line, ...] = ()
    played: int = 0
    coming: tuple[Line, ...] = ()
    pressed_on: tuple[Line, ...] = ()
    stopped: Bookmark | None = None
    interrupted: tuple[Bookmark, ...] = ()

    @property
    def over(self) -> bool:
        return self.played == len(self.reading) and not self.coming

    @property
    def bookmarks(self) -> tuple[Bookmark, ...]:
        """Every reading cut off, most recent last."""
        return (*self.interrupted, *_held(self.stopped))


def begun(playback: Playback) -> Playback:
    """A new reading starts; the reading the latest barge-in cut off joins the earlier ones."""
    return Playback(pressed_on=playback.pressed_on, interrupted=playback.bookmarks[-BOOKMARKS:])


def queued(playback: Playback, line: Line, *, continuing: bool = False) -> Playback:
    """More words of the same streamed reply belong together even if the speaker caught up between them."""
    start = begun(playback) if playback.over and not continuing else playback
    return replace(start, coming=(*start.coming, recording(line)))


def handed(playback: Playback, line: Line) -> Playback:
    """A line hands queued is on its way to the speaker: the next of the reading playing, or the first of a new one, and
    no longer one hands has yet to hand."""
    start = begun(playback) if playback.over else playback
    return replace(start, reading=(*start.reading, recording(line)), coming=_without(start.coming, line))


def streamed(playback: Playback, text: str) -> Playback:
    """A sentence of the model's streamed text is on its way to the speaker. Hands never queued it, so it takes its own
    place in the reading ahead of the lines still coming, an equal one among them included."""
    start = begun(playback) if playback.over else playback
    return replace(start, reading=(*start.reading, Own(text)))


def skipped(playback: Playback, line: Line) -> Playback:
    """The speaker took up a line hands queued and says it as nothing, so will never hand it on: it is not coming."""
    return replace(playback, coming=_without(playback.coming, line))


def _without(coming: tuple[Line, ...], line: Line) -> tuple[Line, ...]:
    """`coming` with the first line equal to `line` taken off it."""
    at = next((at for at, coming_line in enumerate(coming) if coming_line == line), len(coming))
    return (*coming[:at], *coming[at + 1 :])


def finished(playback: Playback) -> Playback:
    """The next sentence of the reading has played to its end. The speaker plays them in the order they were handed, so
    the one that finished is the first that had not; one reported after its reading was cut off changes nothing."""
    return replace(playback, played=min(playback.played + 1, len(playback.reading)))


def barge_in(playback: Playback, cut: int = 0) -> Playback:
    """The user barged in: the reading stops, with what hands had yet to hand of it, and the sentence it stopped on is
    bookmarked to go back to. A reading that had played to its end is not cut off, and leaves nothing to go back to."""
    whole = (*playback.reading, *playback.coming)
    pressed = replace(playback, pressed_on=whole)
    return (
        pressed
        if playback.over
        else replace(
            pressed, reading=whole, played=len(whole), coming=(), stopped=Bookmark(whole, playback.played, cut)
        )
    )


@dataclass(frozen=True)
class Replay:
    """Lines to say again, in order, as they were said, each still whose it was."""

    lines: tuple[Line, ...]


@dataclass(frozen=True)
class NothingBargedIn:
    """No reading was cut off, so there is nowhere to go back to."""


@dataclass(frozen=True)
class NothingSaid:
    """Nothing has been said yet, so there is nothing to say again."""


@dataclass(frozen=True)
class LastOne:
    """The sentence skipped was the last of its reading, so nothing of it is left to say."""


Played = Replay | NothingBargedIn | NothingSaid | LastOne


def resume(playback: Playback) -> tuple[Playback, Played]:
    """ "Go back to what you were talking about": the latest reading cut off before the one the user just barged in on,
    from the start of the sentence it stopped on. The one barged in on is what they are going back from, and is left; with none
    before it, it is the one gone back to."""
    return _popped(playback, playback.interrupted or _held(playback.stopped), 0)


def skip(playback: Playback) -> tuple[Playback, Played]:
    """ "Skip that": the latest reading cut off, from the sentence after the one it stopped on."""
    return _popped(playback, playback.bookmarks, 1)


def repeat(playback: Playback) -> tuple[Playback, Played]:
    """ "Say that again": the reading the user's latest barge-in found, whole, whether it was cut off or played to its end.
    Said whole, it no longer waits to be gone back to."""
    return replace(playback, stopped=None), Replay(playback.pressed_on) if playback.pressed_on else NothingSaid()


def _popped(playback: Playback, stack: tuple[Bookmark, ...], past: int) -> tuple[Playback, Played]:
    """The latest bookmark of `stack` taken off, the rest left as the readings cut off, and its reading from `past`
    lines after the one it stopped on."""
    if not stack:
        return playback, NothingBargedIn()
    *earlier, latest = stack
    rest = latest.lines[latest.at + past :]
    return replace(playback, stopped=None, interrupted=tuple(earlier)), Replay(rest) if rest else LastOne()


def _held(bookmark: Bookmark | None) -> tuple[Bookmark, ...]:
    return () if bookmark is None else (bookmark,)
