"""Voice-to-voice latency, measured where it is felt.

The number the spike exists to produce is the time from the end of the user's clip to
the first audio the speaker plays. This observer watches frames cross processor
boundaries and logs, per user turn, how long after the release the transcript
arrived, the first LLM token arrived, and the output transport started
speaking. Each milestone is logged as it happens, so a leg that fails still
leaves the legs before it on record. Each is also told, as it happens, to
whoever was given to be told: the phone's page, which shows them to the user
holding it. It performs no other effect.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import override

from loguru import logger
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    ErrorFrame,
    Frame,
    LLMTextFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.processors.frame_processor import FrameProcessor

from hands.clock import Clock
from hands.core.place import ReplyTo
from hands.voice import turnstop
from hands.voice.milestone import ClipDiscarded, ClipOpened, ClipReleased, Milestone, Told, TurnUnopened
from hands.voice.turnstop import ClipSent, GateTurnOpened, Words

# The first arrival of each of these frame types in an open window is a milestone. `first audio` is not among them:
# the speaker starting is a transition into sounding rather than a frame, and the frame announcing it is pushed
# once per processor boundary it crosses.
_MILESTONES: dict[type[Frame], Milestone] = {
    Words: "transcript",
    LLMTextFrame: "first LLM token",
}


@dataclass
class Window:
    """The stretch one turn's milestones are measured in: it opens as the user's clip ends and holds what has landed.

    A turn before its release is not represented here, because there is nothing for it to hold. The release is
    what every number in the window is a distance from, so a turn without one measures nothing, and the state
    that would carry it would carry only a timestamp nobody reads [LAW:types-are-the-program]. The release is
    therefore not a field that may be absent — it is the thing that brings the window into being.
    """

    released: float
    reply_to: ReplyTo
    milestones: dict[Milestone, float] = field(default_factory=lambda: dict[Milestone, float]())


@dataclass
class Turn:
    """The user's turn being taken in, since the last one ended: whether any clip of it had words, whether a stage
    failed while it was taken in, whether it took over from hands (`hands.voice.turnstart`), the window its last release
    opened, and the window its first release found open.

    A turn is Pipecat's and takes in every clip opened before the clip owner was done with the one before (see
    hands.voice.turnstop), so whether anything is sent to the model is a fact of the turn and of no one clip: a clip
    with nothing said in it, or one Whisper failed on, released beside one whose words are in, is still answered.
    """

    said: bool = False
    failed: bool = False
    barged_in: bool = False
    released: Window | None = None
    found: Window | None = None
    # The id of the stop that ended the turn before: Pipecat numbers every frame from one count, so a barge-in of this
    # turn's is a frame numbered past it, and the last turn's barge-in, still crossing boundaries, is not.
    since: int = -1


class LatencyObserver(BaseObserver):
    """Log each milestone's distance from the end of the user's clip, per turn, and tell `told` each clip `clips` opens, sends or
    discards, each turn it never heard, and each milestone of a turn, as it lands."""

    def __init__(self, clock: Clock, clips: FrameProcessor, told: Callable[[Told, ReplyTo | None], None]) -> None:
        # Pipecat's observer base takes untyped **kwargs; nothing is passed.
        super().__init__()
        self._clock = clock
        self._clips = clips
        self._told = told
        self._window: Window | None = None
        self._turn = Turn()
        # The last error taken, by its frame's id.
        self._erred: int | None = None
        # Who is sounding. Every frame below is pushed once per processor boundary it crosses, so what this records is
        # the transition, and the transition is the event: the speaker going from silent to sounding is the first audio
        # [LAW:one-source-of-truth].
        self._speaking = False

    @override
    async def on_push_frame(self, data: FramePushed) -> None:
        now = self._clock.now()
        frame = data.frame
        # [LAW:one-source-of-truth] a clip opens and ends once, as the clip owner pushes it: every later push is the same
        # frame crossing the next boundary, and may come after the next clip has opened. A clip thrown away, a wake that
        # asked nothing, is no release: nothing of it is sent, so there is no reply to time from it, and a turn the owner
        # never heard open has no clip to time anything from.
        match frame:
            case GateTurnOpened(clip=clip, turn=turn) if data.source is self._clips:
                self._told(ClipOpened(clip, turn), clip.reply_to)
                return
            case turnstop.ClipDiscarded(clip=clip) if data.source is self._clips:
                self._told(ClipDiscarded(clip), clip.reply_to)
                return
            case turnstop.TurnUnheard(turn=turn) if data.source is self._clips:
                self._told(TurnUnopened(turn), None)
                return
            case ClipSent(clip=clip) if data.source is self._clips:
                # The release is what the window's numbers are measured from, so it is also what opens the window.
                if self._turn.released is None:
                    self._turn.found = self._window
                self._window = self._turn.released = Window(released=now, reply_to=clip.reply_to)
                self._told(ClipReleased(clip), clip.reply_to)
                return
            case _:
                pass
        if isinstance(frame, BotStartedSpeakingFrame):
            if not self._speaking:
                self._first_audio(now)
            self._speaking = True
            return
        if isinstance(frame, BotStoppedSpeakingFrame):
            self._speaking = False
            if self._turn.found is not None and "first audio" in self._turn.found.milestones:
                # So is a window the turn found open, which the turn gives back if it takes nothing over.
                self._turn.found = None
            if self._window is not None and "first audio" in self._window.milestones:
                # The window closes when the audio it was waiting for has finished, so the next utterance with
                # no user behind it is recognised as one. Left open, the first turn of a session stays open for
                # the rest of it: every later narration finds `first audio` already marked and is logged
                # nowhere, which is the measurement this observer exists for. A window that a barge-in's release
                # opened has no first audio yet, so the stop ending the utterance being cut off leaves it alone.
                self._window = None
            return
        if isinstance(frame, UserStoppedSpeakingFrame):
            # The user aggregator says the turn ended, ahead of sending the model whatever words it had. The turn taken
            # in from here is a new one, which is also what makes the later pushes of this frame say nothing: they
            # find a turn nothing was released in.
            turn, self._turn = self._turn, Turn(since=frame.id)
            if self._window is not None and self._window is turn.released and not turn.said:
                # A turn with no words sends the model nothing, so no reply is coming to wait for: Whisper found
                # nothing said in it, or failed on it. The window closes with it, so the next thing hands says, the
                # failure included, is not timed as its answer.
                self._take(self._window, "failed" if turn.failed else "no words", now)
                # A turn that never took over cut nothing off, so the reply it found on its way is still coming.
                self._window = None if turn.barged_in else turn.found
            return
        if isinstance(frame, UserStartedSpeakingFrame):
            self._turn.barged_in |= frame.id > self._turn.since
            return
        if isinstance(frame, ErrorFrame):
            # One error is one failure, however many boundaries its frame crosses: taken by the frame's identity, since
            # it is still crossing them, upstream, while the turn it failed in ends downstream.
            if frame.id != self._erred:
                self._erred = frame.id
                match self._window:
                    case None:
                        # No release is waiting on anything, so the error is of nothing a user asked for.
                        pass
                    case window if window is self._turn.released:
                        # The turn is still being taken in, so nothing has been asked of the model for it: a clip
                        # Whisper failed on ends the wait only if the turn ends with no words from any other.
                        self._turn.failed = True
                    case window:
                        # The turn this release was of has been sent, so what failed is its reply. What hands says
                        # next is the failure, said by the system channel, and no answer to time.
                        self._take(window, "failed", now)
                        self._window = None
            return
        if isinstance(frame, Words):
            self._turn.said = True
        milestone = _MILESTONES.get(type(frame))
        if milestone is not None and self._window is not None:
            self._take(self._window, milestone, now)

    def _take(self, window: Window, milestone: Milestone, at: float) -> None:
        """Log `milestone`'s distance from the release, and tell it, the first time it lands in this window.

        Demanding a `Window` rather than an optional one is the whole of the rule a milestone is subject to: a milestone
        belongs to a turn once that turn has a release, so a caller holding no window has nothing to take and no
        distance to report [LAW:parse-dont-validate]. A transcript that arrived before the release did not answer
        it, and attributing one to the other would report a number measuring nothing.
        """
        if milestone in window.milestones:
            return
        window.milestones[milestone] = at
        logger.info(f"latency: {milestone} {(at - window.released) * 1000:.0f} ms after the clip's end")
        self._told(milestone, window.reply_to)

    def _first_audio(self, at: float) -> None:
        """Say when the speaker went from silent to sounding: its distance from a release, or that none asked for it.

        Speech nobody asked for out loud — a turn's summary, an announcement — has no release to measure from,
        and is the larger half of what this daemon says. Its own time is what a Stop's audit line is subtracted
        from to get how long a turn took to be heard, so it is said even while the user holds push-to-talk down.

        What is said once is the transition, never the frame: an utterance raised four started-speaking pushes
        between one start and one stop, measured live, and four identical lines are four utterances to a reader
        [LAW:one-source-of-truth]. That same transition is what keeps the trailing pushes of an utterance a user
        barged in over from marking `first audio` on the window that user's release then opens — the speaker was
        already sounding when they arrived, so they start nothing.
        """
        if self._window is None:
            logger.info("latency: first audio, answering no user turn")
            return
        self._take(self._window, "first audio", at)
