"""The floor: while the user's turn is open, what hands tells of the sessions waits, and follows the turn soonest first.

The floor is taken as a clip opens, when the clip owner says the user started speaking (`TurnOpened`), whether or not the turn
has cut hands off yet (`hands.voice.turnstart`). It is given back once the user aggregator says the turn stopped, every
clip it took in transcribed and sent, unless a clip has opened since: that stop comes back up as a system frame, and a
press just after it can pass the floor on its way down first, opening the next turn. What waited is
given back into the aggregator's queue behind the frame that closed the turn, so the user's words reach the model first
and what hands had to say follows them. A session that stops while the user talks is announced after they let go, never
over them. The floor sends what waited as a group. The brain can still be busy with the user's
words, so only when it takes the next announcement does it decide which requests still wait and which results belong
together. The system voice reports the model's own failures and is queued past the model, at the TTS.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import override

from pipecat.frames.frames import DataFrame, Frame, UninterruptibleFrame, UserStoppedSpeakingFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from hands.clock import Clock
from hands.core.attention import Attention
from hands.core.pending import Finished, Unread, coalesce
from hands.core.session import Session, SessionId
from hands.voice.clips import Clip
from hands.voice.speech import Aloud, Names, Narrated, Unprompted, frames, sent
from hands.voice.turnstop import TurnOpened, TurnResolved


@dataclass
class _Given(DataFrame):
    """The turn closed: queued behind every frame that reached the floor before the close, so what waited is passed on
    after the user's words, and nothing arriving after it passes ahead of what is still held."""


@dataclass
class _Taken:
    """The user has the floor: the clips it saw open that the clip owner is not done with, whether the turn is still open, and
    what hands had to say meanwhile, in order, each with when it came."""

    clips: set[Clip]
    open: bool = True
    held: list[tuple[Unprompted, float]] = field(default_factory=list[tuple[Unprompted, float]])


class Floor(FrameProcessor):
    """Holds what hands tells of the sessions while the user's turn is open, and lets it go, soonest first, as the turn
    closes; what arrives with no turn open is let go at once, the same way."""

    def __init__(
        self,
        names: Names,
        live: Callable[[], Mapping[SessionId, Session]],
        clock: Clock,
    ) -> None:
        super().__init__()  # (untyped in Pipecat)
        self._names = names
        self._live = live
        self._now = clock.now
        self._taken: _Taken | None = None

    @override
    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        match frame, self._taken:
            # [LAW:one-source-of-truth] a turn starts as its first clip opens, and cuts hands off only later where the
            # voice opened it, so the floor is taken as the clip opens: the user is speaking from then.
            case TurnOpened(clip=clip), None:
                self._taken = _Taken({clip})
                await self.push_frame(frame, direction)
            case TurnOpened(clip=clip), _Taken() as taken:
                taken.clips.add(clip)
                # A press before what the last turn held was given back: it waits out this turn as well.
                taken.open = True
                await self.push_frame(frame, direction)
            case UserStoppedSpeakingFrame(), _Taken() as taken:
                # [LAW:no-ambient-temporal-coupling] system frames are handled on their own task beside the data frames;
                # the release goes through the data queue, so the one task that holds is the one that gives back.
                # A clip that opened since is the next turn's, which keeps the floor until it stops.
                taken.open = bool(taken.clips)
                await self.push_frame(frame, direction)
                await self.queue_frame(_Given())
            case TurnResolved(clip=clip), _Taken() as taken:
                # On its way to the aggregator, which stops the turn only once this has reached it.
                taken.clips.remove(clip)
                await self.push_frame(frame, direction)
            case _Given(), _Taken(open=False, held=held):
                self._taken = None
                if not held:
                    return
                await self.push_frame(self._release(held))
            case _Given(), _:
                # The close of a turn a later press reopened: that turn's own close gives everything back.
                pass
            case Unprompted() as unprompted, _Taken(held=held):
                held.append((unprompted, self._now()))
            case Unprompted() as unprompted, None:
                await self.push_frame(self._release([(unprompted, self._now())]))
            case _:
                await self.push_frame(frame, direction)

    def _release(self, came: list[tuple[Unprompted, float]]) -> "AnnouncementsReady":
        now = self._now()
        for each, since in came:
            for utterance in each.utterances:
                utterance.annotate(held_ms=round((now - since) * 1000, 3))
        return AnnouncementsReady(tuple(each for each, _ in came), self._names, self._live)


@dataclass
class AnnouncementsReady(DataFrame, UninterruptibleFrame):
    """One release from the floor, kept together through the user aggregator."""

    notices: tuple[Unprompted, ...]
    names: Names
    live: Callable[[], Mapping[SessionId, Session]]


class Announcements:
    """Everything the floor released while the brain was busy, in the order it arrived."""

    def __init__(self, batch: AnnouncementsReady, arrived: float) -> None:
        self._names = batch.names
        self._live = batch.live
        self._waiting: list[tuple[Unprompted, float]] = []
        self.add(batch, arrived)

    def __bool__(self) -> bool:
        return bool(self._waiting)

    def add(self, batch: AnnouncementsReady, arrived: float) -> None:
        self._waiting.extend((notice, arrived) for notice in batch.notices)

    def needs_attention(self) -> bool:
        return any(notice.current is not None for notice, _ in self._waiting)

    def take(self, attention: Attention) -> tuple[Aloud | Narrated, float] | None:
        # [LAW:single-enforcer] Only coalesce decides ordering and folds. Keep the remaining
        # sources separate until their own turn, since the listener may change a watch meanwhile.
        held = self._waiting
        eligible = [i for i, (notice, _) in enumerate(held) if notice.current is None or notice.current(attention)]
        live = self._live()
        told = coalesce([held[i][0].pending for i in eligible], live)
        retained = {eligible[i] for item in told for i in item.sources}
        for i, (notice, _) in enumerate(held):
            if i not in retained:
                for utterance in notice.utterances:
                    utterance.settle("dropped")
        remaining = {eligible[i] for item in told[1:] for i in item.sources}
        self._waiting = [pair for i, pair in enumerate(held) if i in remaining]
        if not told:
            return None
        next_up = told[0]
        utterances = tuple(u for i in next_up.sources for u in held[eligible[i]][0].utterances)
        for utterance in utterances:
            utterance.annotate(told=type(next_up.pending).__name__, folded=len(next_up.sources))

        def name(session: SessionId) -> str:
            label = self._names(session)
            # A final turn can still be heard after its terminal closes. Another open
            # session may already be using that project name.
            if isinstance(next_up.pending, Finished | Unread) and session not in live:
                return f"{label} (now closed)"
            return label

        (frame,) = sent(frames(next_up.pending, name), utterances)
        return frame, held[eligible[next_up.sources[0]]][1]
