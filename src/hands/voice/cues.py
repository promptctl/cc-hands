"""Cues: earcons, the short tones that say what hands is doing without a word, each with the terminal line it shows.

A turn's edges are cued as the gate moves: the tone goes to the speaker ahead of anything else and is short and
soft enough to leave the microphone open, so a word said over it reaches Whisper whole. The rest are cues for silence:
hands has received a turn, and hands is acting. They are owed as it happens and played once neither hands nor the user
is speaking, so none is ever heard over a voice.
"""

import asyncio
import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache, partial
from typing import Protocol

import numpy as np
from loguru import logger

from hands.clock import Clock
from hands.core.place import ReplyTo
from hands.sessions.audit import Cued, Played
from hands.voice.desk import ModeChanged
from hands.voice.floorcontrol import Move
from hands.voice.pushtotalk import MAX_SPEECH_SECONDS

CUE_SECONDS = 0.06
# About -16 dBFS against replies that peak near full scale: heard over the room, never louder than the voice.
CUE_LEVEL = 0.16


@dataclass(frozen=True)
class Cue:
    """One earcon: the line the terminal shows, and the pitches its tone glides between, one tone per pair."""

    line: str
    glides: tuple[tuple[float, float], ...]


# Rising opens, falling sends, and a low pair drops: three shapes told apart without looking.
OPENED = Cue("turn: started", ((660.0, 990.0),))
SENT = Cue("turn: ended", ((990.0, 660.0),))
DROPPED = Cue("turn: dropped", ((330.0, 330.0), (330.0, 330.0)))
# Sent, as a release sends: the line alone says the limit ended it, with push-to-talk perhaps still held.
TIMED_OUT = Cue(f"turn: ended, open {MAX_SPEECH_SECONDS:.0f}s", SENT.glides)
# The desk's listening mode changing (`hands.voice.desk`): two falling tones as the microphone goes off between turns, but for the
# follow-up window, two rising as it listens for the wake word, and three rising in conversation mode. Two tones or more, so none
# is taken for a turn opening or ending, and the wake word's and conversation mode's told apart by count.
OFF = Cue("desk: push-to-talk", ((990.0, 660.0), (990.0, 660.0)))
WAKE_WORD = Cue("desk: listening for the wake word", ((660.0, 990.0), (660.0, 990.0)))
CONVERSATION = Cue("desk: conversation mode", ((660.0, 990.0), (660.0, 990.0), (660.0, 990.0)))
# The follow-up window opening (`hands.voice.desk`): a dip, one tone falling and one rising, above a turn edge's pitches, so it
# is taken neither for a turn's edge, one tone, nor for a listening mode, whose tones all go one way.
FOLLOW_UP_WINDOW = Cue("desk: the follow-up window is open", ((1175.0, 880.0), (880.0, 1175.0)))


@dataclass(frozen=True)
class IdleCue:
    """A cue for silence, and how long after it plays it waits before playing again: what is owed meanwhile plays as
    one when that time is up."""

    cue: Cue
    spacing: float
    reply_to: ReplyTo | None = None


# Above a turn edge's pitches: a high pair stepping up says the words reached the model, which is heard once per turn; a
# single mid tone says hands, or the session in focus, did something, and is heard at most every two seconds however
# much it does, since a tone for every act is a rattle the user stops hearing.
RECEIVED = IdleCue(Cue("turn: received", ((1320.0, 1320.0), (1760.0, 1760.0))), 0.0)
WORKING = IdleCue(Cue("working", ((880.0, 880.0),)), 2.0)


def cues(move: Move) -> tuple[Cue, ...]:
    """What a move shows and plays: the turn's edges; nothing of the microphone arming, which every Shift does; and
    nothing of the desk's hearing the room, which its listening mode's cue says (`mode_cue`), or the follow-up window's."""
    match move:
        case "start":
            return (OPENED,)
        case "stop":
            return (SENT,)
        case "drop":
            return (DROPPED,)
        case "timeout":
            return (TIMED_OUT,)
        case "arm" | "disarm" | "listen" | "deafen":
            return ()


def mode_cue(changed: ModeChanged) -> Cue:
    """What a change of the desk's listening mode plays: the mode it went to."""
    match changed.now:
        case "off":
            return OFF
        case "wake word":
            return WAKE_WORD
        case "conversation":
            return CONVERSATION


@cache
def sound(cue: Cue, sample_rate: int, channels: int) -> bytes:
    """The cue's tones one after another as 16-bit PCM, each followed by a tone's length of silence."""
    n = round(sample_rate * CUE_SECONDS)
    seconds = n / sample_rate
    t = np.arange(n) / sample_rate
    # A raised-cosine envelope: a tone that starts or stops at full level clicks.
    envelope = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / (n - 1))
    tones: list[np.ndarray] = []
    for start, end in cue.glides:
        # The phase of a linear glide from `start` to `end` Hz over the tone.
        phase = 2 * np.pi * (start * t + (end - start) * t**2 / (2 * seconds))
        tones += [CUE_LEVEL * envelope * np.sin(phase), np.zeros(n)]
    mono = (np.concatenate(tones) * 32767).astype(np.int16)
    return np.repeat(mono, channels).tobytes()


def _delivered(record: Callable[[Cued], None], line: str, folded: int, waited: float, written: asyncio.Future[bool]) -> None:
    place: Played = "phone" if not written.cancelled() and written.result() else "undelivered"
    record(Cued(line, folded, waited, place))


class IdleSpeaker(Protocol):
    """A speaker that says when nobody is speaking, and plays a cue at once, saying where it went."""

    @property
    def idle(self) -> asyncio.Event: ...

    def cue(self, cue: Cue, reply_to: ReplyTo | None, *, owed_at: float) -> Played | asyncio.Future[bool]: ...


class IdleCues:
    """The cues owed to silence, and their one player: anything may owe one, before or after the speaker exists."""

    def __init__(self, clock: Clock) -> None:
        # [LAW:no-shared-mutable-globals] written only by `owe`, read only by `keep_playing`.
        self._owed: asyncio.Queue[tuple[IdleCue, float]] = asyncio.Queue()
        # [LAW:effects-at-boundaries] the time a spacing is counted in and the waiting it out are one clock's, as the
        # brain's stage takes them, so the spacing is waited on the clock it is read from.
        self._clock = clock

    def owe(self, cue: IdleCue) -> None:
        self._owed.put_nowait((cue, self._clock.now()))

    async def keep_playing(self, speaker: IdleSpeaker, record: Callable[[Cued], None]) -> None:
        """Play each cue owed once nobody is speaking and its spacing is up, until cancelled. What is owed of one cue
        while it waits is played with it, once, so a burst of acts is one tone."""
        held: dict[IdleCue, list[float]] = {}
        last: dict[IdleCue, float] = {}

        def due(cue: IdleCue) -> float:
            return last.get(cue, -math.inf) + cue.spacing

        while True:
            soonest = min((due(cue) for cue in held), default=math.inf)
            self._hold(held, await self._owed_within(soonest - self._clock.now()))
            await speaker.idle.wait()
            self._hold(held, self._drained())
            now = self._clock.now()
            for cue in [cue for cue in held if due(cue) <= now]:
                ats = held.pop(cue)
                if cue.spacing:
                    last[cue] = now
                logger.info(cue.cue.line)
                # [LAW:no-ambient-temporal-coupling] A folded tone is still due if the latest
                # event it stands for came after the desk was unmuted. Only the desk decides.
                played = speaker.cue(cue.cue, cue.reply_to, owed_at=ats[-1])
                # [LAW:nothing-unseen] which cue played and where, how many it stood for, and how long it was held.
                if isinstance(played, asyncio.Future):
                    played.add_done_callback(partial(_delivered, record, cue.cue.line, len(ats), now - ats[0]))
                else:
                    record(Cued(cue.cue.line, len(ats), now - ats[0], played))

    async def _owed_within(self, seconds: float) -> list[tuple[IdleCue, float]]:
        """Every cue owed now, waiting up to `seconds` of the clock's time for one if none is."""
        if not self._owed.empty() or seconds <= 0:
            return self._drained()
        owed = asyncio.ensure_future(self._owed.get())
        waits = {owed} if math.isinf(seconds) else {owed, asyncio.ensure_future(self._clock.sleep(seconds))}
        try:
            await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
        finally:
            # A get cancelled after a cue was put leaves the cue in the queue, where the next drain finds it.
            for wait in waits:
                wait.cancel()
        # [LAW:no-silent-failure] a pause that failed says so, and is not taken for the spacing being up.
        for wait in waits - {owed}:
            if wait.done() and not wait.cancelled():
                wait.result()
        return [owed.result(), *self._drained()] if owed.done() else self._drained()

    def _drained(self) -> list[tuple[IdleCue, float]]:
        owed: list[tuple[IdleCue, float]] = []
        while not self._owed.empty():
            owed.append(self._owed.get_nowait())
        return owed

    @staticmethod
    def _hold(held: dict[IdleCue, list[float]], owed: list[tuple[IdleCue, float]]) -> None:
        for cue, at in owed:
            held.setdefault(cue, []).append(at)
