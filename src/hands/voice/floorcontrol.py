"""Floor control: the gate is the voice activity detector and the microphone mute.

Pipecat's turn machinery, and the clip owner that cuts the clips every model hears, both run off the gate. So the gate
*is* the VAD: every gate write reaches the pipeline in-band, as a `GateWritten` frame ahead of the audio frames captured
under it, and the clip owner (`hands.voice.clipowner`) pushes the user's start and stop of speech where those writes
open and end a turn. The gate is also the mute: the microphone bytes are silence unless a turn is arming or open, or
the place listens (applied where they are captured, in `hands.voice.microphone`), and a clip's audio begins at its
press, so what was said before the press meant talk is kept. Audio frames always flow; only their content follows the
gate. The turn strategies open and close the user turn on those frames (`hands.voice.turnstart`,
`hands.voice.turnstop`), and turnstart's barge-in broadcasts the interruption that flushes queued speech. While the
gate is `up`, whatever the microphone hears, including the pipeline's own speech, is silence to the pipeline.

Push-to-talk is pressed at a place: the desk, by Right Shift, or the phone, by its page's button. The gate holds where
hands is: the pipeline hears that place's microphone and answers on its speaker. Only the user's hand opening a turn at
the other place moves it, or a call; the hand's move sends the clip open where hands was.

The gate is the one place that says who may open a turn, press over one and end one: its position names who has a turn
arming and who has a clip open, so a rule about whose a turn is is a transition of that position, and what follows a turn
is told by the gate as it opens and ends one.
"""

import asyncio
import threading
from collections import deque
from collections.abc import AsyncGenerator, Callable
from contextlib import AbstractContextManager, aclosing
from dataclasses import dataclass, replace
from typing import Literal

from pipecat.frames.frames import InputAudioRawFrame, SystemFrame

from hands.clock import Clock
from hands.core.place import ClientCall, Modality, Place, ReplyTo, modality_at
from hands.sessions.audit import Record
from hands.sessions.wide import begun, ended
from hands.threads import ThreadsafeQueue
from hands.voice.clips import Fate, ReferenceFrames, Sound, samples_before, slot
from hands.voice.pushtotalk import Instant
from hands.voice.trigger import PhoneListeningMode, Trigger, by_hand, place_of
from hands.voice.voiceturn import TurnId

# [LAW:types-are-the-program] the gate is up, and the pipeline hears silence; listening, the desk heard between turns in
# wake word or conversation mode, or off in the follow-up window, so a turn the voice opens keeps the words said before
# the detector was sure of them; arming, pressed but not yet meaning talk, which hears so the words said before it does
# are kept; or down, a clip. The edges decide every move, so the gate never sees one that is not a transition.
GateState = Literal["up", "listening", "arming", "down"]

# The moves of the gate that begin something: a press, an open clip, or a place's listening, and take them back.
Beginning = Literal["arm", "disarm", "start", "listen", "deafen"]
# The moves that end a clip: sent as it stands, thrown away, or sent for being open too long.
Ending = Literal["stop", "drop", "timeout"]
# Every move of the gate: push-to-talk's, the wake word's throwing away of a wake that asked nothing, and the desk's
# (`hands.voice.desk`) having the microphone listen between turns, and stop.
Move = Beginning | Ending

# Why a voice may not open a turn: hands is at the other place; the place it is at does not listen; or a turn is open or being
# opened there.
Refusal = Literal["elsewhere", "deaf", "busy"]

# What ended a turn: the trigger whose move it was, a call that came or went, or a place's listening mode going off,
# which no trigger is the turn of.
Cause = Trigger | Literal["call", "listening mode"]


@dataclass(frozen=True)
class Resting:
    """No turn arming and no clip open. `last` is the trigger that opened the last turn."""

    last: Trigger


@dataclass(frozen=True)
class Arming:
    """`by` has a press down that does not yet mean talk. `last` is the trigger that opened the last turn."""

    by: Trigger
    last: Trigger


@dataclass(frozen=True)
class Open:
    """A clip is open, and `by` opened it: the one trigger that may end it."""

    by: Trigger


# [LAW:types-are-the-program] who has what: nobody, a press that has not yet meant talk, or a clip. A press over a clip, a
# clip with no opener and a press with no presser are none of them writable.
Position = Resting | Arming | Open


@dataclass(frozen=True)
class GateOpened:
    """The gate opened turn `turn` for `by`, at `at`."""

    turn: TurnId
    by: Trigger
    at: Instant


def fate_of(move: Ending) -> Fate:
    """How a turn ends under `move`: thrown away by a drop, and sent as it stands by the others."""
    return "dropped" if move == "drop" else "sent"


@dataclass(frozen=True)
class GateEnded:
    """The gate ended turn `turn`, by `move`, because `by` moved it."""

    turn: TurnId
    move: Ending
    by: Cause


@dataclass(kw_only=True)
class GatedAudio(InputAudioRawFrame):
    """Microphone audio as the pipeline receives it, muted by the gate state it was captured under.

    [LAW:one-source-of-truth] it carries no copy of that state: the gate it was captured under is the last `GateWritten`
    ahead of it in the pipeline's input, so no frame can contradict the gate writes."""

    # The same sound as the microphone captured it, before the echo canceller and as long as `audio`, muted by the gate
    # as it is; the phone is heard through no canceller, so there it is `audio` itself.
    capture: bytes
    # What the desk's speaker was playing as it was captured, the echo canceller's reference for each 10 ms of `audio`;
    # None at the phone, whose own canceller is told what it plays, and hands is not.
    reference: ReferenceFrames


@dataclass(frozen=True)
class Gate:
    """The pure floor control state: who has a turn arming or a clip open, the place hands is at, which places listen
    between turns, and how each turn it has ended ended."""

    position: Position = Resting("push-to-talk")
    place: Place = "desk"
    # [LAW:one-source-of-truth] the places that listen between turns: the desk in wake word or conversation mode, the
    # phone in wake word mode, which its page tells for the call and no longer. Each place's own, so the desk's listening
    # mode and the phone's never move each other.
    listening: frozenset[Place] = frozenset()
    # [LAW:no-ambient-temporal-coupling] each turn's outcome is recorded in order, not left in a gate state: one move
    # can end a turn and open the next, so the clip owner reads each turn's end and outcome off this record as it grows.
    ended: tuple[Fate, ...] = ()
    # The connected call may still be present while the desk holds the floor.
    phone_call: ClientCall | None = None
    phone_client_recognizes: bool = False

    @property
    def state(self) -> GateState:
        """The gate state the pipeline reads. At rest it follows what listens, so it cannot say a place listens that does not."""
        match self.position:
            case Resting():
                return "listening" if self.place in self.listening else "up"
            case Arming():
                return "arming"
            case Open():
                return "down"

    @property
    def opened(self) -> Trigger:
        """The trigger that opened the last turn, as it opened it: what reads a clip's opening reads the trigger that opened
        it, whichever is in use by the time its words arrive."""
        match self.position:
            case Resting(last=last) | Arming(last=last):
                return last
            case Open(by=by):
                return by

    def step(self, move: Move, by: Trigger) -> tuple[tuple[Move, ...], "Gate"]:
        """The moves the gate made as `by` made `move`, in order, and the gate after them; none, and itself, where it did
        nothing to the turn.

        [LAW:single-enforcer] the one place the rules of who may open a turn, press over one and end one are kept. Hands
        is moved only by the user's hand opening a turn at the other place, or by a call: a voice, which can be anyone's or
        nobody's, arms only where hands is, at a place that listens, with nothing pressed or open (`refusal`), starts only
        what it armed, and a Shift typed at the desk while the user talks on the phone arms nothing. A clip is ended by
        the trigger that opened it, once. A hand's arm over a clip sends it first, and so does its start over another trigger's,
        which over a press another has made lets it go, and so does a place going deaf over what its voice has open: every move
        the gate made is in the moves it returns, and nothing else of it is, for what follows each.
        """
        at = place_of(by)
        here = at == self.place
        hand = by_hand(by)
        match move, self.position:
            case "listen", _:
                return (move,), replace(self, listening=self.listening | {at})
            case "deafen", _:
                gone, gate = self._without_voice_at(at)
                return (*gone, move), replace(gate, listening=gate.listening - {at})
            case "arm", _ if here and (hand or self.refusal(by) is None):
                left, gate = self._vacated(by)
                return (*left, move), replace(gate, position=Arming(by, gate.opened))
            case "disarm", Arming(by=presser, last=last) if here and presser == by:
                return (move,), replace(self, position=Resting(last))
            case "start", Open(by=opener) if hand and here and opener == by:
                # The same trigger's press over its own clip goes on with it: it opens nothing, and the gate makes no move.
                return (), self
            case "start", _ if hand:
                # [LAW:dataflow-not-control-flow] hands goes where the turn opens: a clip open where it was is sent, and
                # where it already is, another trigger's is sent.
                left, there = self._moved(at)
                sent, gate = there._vacated(by)
                return (*left, *sent, move), replace(gate, position=Open(by))
            case "start", Arming(by=presser) if here and presser == by:
                return (move,), replace(self, position=Open(by))
            case ("stop" | "drop" | "timeout") as ending, Open(by=opener) if here and opener == by:
                return (ending,), replace(self, position=Resting(by), ended=(*self.ended, fate_of(ending)))
            case _:
                return (), self

    def took(self, move: Move, by: Trigger) -> tuple[Move, ...]:
        """The moves the gate made as `by` made `move`."""
        return self.step(move, by)[0]

    def after(self, move: Move, by: Trigger) -> "Gate":
        """The gate once `by` made `move`."""
        return self.step(move, by)[1]

    def refusal(self, by: Trigger) -> Refusal | None:
        """Why a voice, `by`, may not arm a turn now, or None where it may."""
        match place_of(by) == self.place, self.position:
            case False, _:
                return "elsewhere"
            case True, Arming() | Open():
                return "busy"
            case True, Resting():
                return None if self.place in self.listening else "deaf"

    def moved(self, to: Place) -> "Gate":
        """The gate once hands is at `to`: a clip open at the place it leaves is sent as it stands, and a press there is let go."""
        return self._moved(to)[1]

    def _moved(self, to: Place) -> tuple[tuple[Move, ...], "Gate"]:
        """The moves made, and the gate, once hands is at `to`."""
        if to == self.place:
            return (), self
        left, gate = self._vacated(None)
        return left, replace(gate, position=Resting(gate.opened), place=to)

    def called(
        self, to: Place, call: ClientCall | None = None, *, client_recognizes: bool = False,
    ) -> tuple[tuple[Move, ...], "Gate"]:
        """The moves made, and the gate, once a call has come, `to` the phone, or gone, `to` the desk.

        A page can call again by itself, so a call that comes never cuts off a press or a clip at the desk, whoever's:
        hands stays for it, and the phone's first press takes it there. One that goes takes the phone's audio with it,
        so its clip is sent as it stands. The phone's listening is the call's: a call that comes or goes leaves it off."""
        gate = replace(
            self, listening=self.listening - {"phone"},
            phone_call=call if to == "phone" else None,
            phone_client_recognizes=to == "phone" and client_recognizes,
        )
        match to, self.position:
            case "phone", Arming() | Open():
                return (), gate
            case _:
                return gate._moved(to)

    def _vacated(self, by: Trigger | None) -> tuple[tuple[Move, ...], "Gate"]:
        """The moves made, and the gate, once what is held is cleared for `by`: a clip open is sent as it stands, and a press
        that is not `by`'s is let go. `by` None clears a press whoever's."""
        match self.position:
            case Open(by=opener):
                return ("stop",), replace(self, position=Resting(opener), ended=(*self.ended, "sent"))
            case Arming(by=presser, last=last) if presser != by:
                return ("disarm",), replace(self, position=Resting(last))
            case _:
                return (), self

    def _without_voice_at(self, place: Place) -> tuple[tuple[Move, ...], "Gate"]:
        """The moves made, and the gate, once what a voice holds at `place` is cleared, as the place stops listening."""
        match self.position:
            case Open(by=holder) | Arming(by=holder) if place_of(holder) == place and not by_hand(holder):
                return self._vacated(None)
            case _:
                return (), self

    @property
    def turn(self) -> TurnId:
        """The gate's number for the turn open, or the next to open: how many turns it has ended. A press learns the turn
        it opens from it, and the clip owner numbers the clip the turn opens with it, so the two are bound exactly."""
        return TurnId(len(self.ended))

    def hears(self, place: Place) -> bool:
        """Whether the pipeline hears the microphone at `place`: only hands' own, so one stream of frames reaches the clip owner."""
        return place == self.place

    @property
    def turn_open(self) -> bool:
        """A turn is open: what the microphone hears now is the user's turn."""
        return isinstance(self.position, Open)

    @property
    def phone_mode(self) -> PhoneListeningMode:
        """The listening mode the phone's page has it in for this call."""
        return "wake word" if "phone" in self.listening else "off"

    @property
    def listener(self) -> ReplyTo | None:
        """The listener for a new spoken question. A call may connect during a desk turn."""
        return self.phone_call if self.place == "phone" else "desk"

    @property
    def at_phone(self) -> PhoneListeningMode | None:
        """The phone's listening mode where hands is at the phone; None at the desk, whose mode is the desk's own."""
        return self.phone_mode if self.place == "phone" else None

    def audible(self, audio: bytes) -> bytes:
        """The microphone bytes as the pipeline hears them: intact while a turn is arming or open, or hands is at a place that listens,
        silence otherwise."""
        # [LAW:dataflow-not-control-flow] a frame of the same length always
        # goes out, so the clip owner sees an unbroken stream; the gate
        # only decides its content.
        return audio if self.state in ("listening", "arming", "down") else bytes(len(audio))

    def framed(
        self, audio: bytes, capture: bytes, reference: ReferenceFrames, sample_rate: int, num_channels: int
    ) -> GatedAudio:
        """A frame of audio captured at the active input, muted as this gate mutes it: `audio` as the pipeline receives
        it, `capture` as the microphone captured it, and the speaker's `reference` over it, which the gate never
        mutes."""
        return GatedAudio(
            audio=self.audible(audio),
            capture=self.audible(capture),
            reference=reference,
            sample_rate=sample_rate,
            num_channels=num_channels,
        )


@dataclass(kw_only=True)
class GateWritten(SystemFrame):
    """A gate write, delivered in-band with the microphone frames: every frame after this one, up to the next write, was
    captured under this gate.

    [LAW:no-ambient-temporal-coupling] a system frame, as `InputAudioRawFrame` is, so no processor's priority queue
    reorders the two."""

    gate: Gate


@dataclass(frozen=True)
class Framed:
    """A captured buffer as the frame the pipeline receives, and the gate state it was captured under."""

    gate: Gate
    frame: GatedAudio
    offset: int = 0


# A live callback normally reaches release within the hardware and processor delay.
# A stalled stream must still send the turn. Half a second also covers the worker's 200 ms queue.
DESK_RELEASE_LIMIT = 0.5


@dataclass(frozen=True)
class _DeskRelease:
    """The previously open turn and the gate writes awaiting its last samples."""

    at: Instant
    before: Gate
    since: Instant | None
    end: GateWritten
    audio: ThreadsafeQueue[GatedAudio | None]


@dataclass(frozen=True)
class _DeskBuffer:
    """Timestamped PCM and its reference, which is aligned to 10 ms slots."""

    sound: Sound
    at: Instant
    rate: int
    channels: int

    def between(self, gate: Gate, start: int, stop: int) -> GatedAudio | None:
        if start >= stop:
            return None
        # [LAW:one-source-of-truth] Keep the reference grid and mask samples
        # outside the turn. A boundary inside a slot preserves both sides.
        stride = 2 * self.channels * slot(self.rate)
        first = start // stride
        after = (stop + stride - 1) // stride
        prefix = bytes(start - first * stride)
        suffix = bytes(after * stride - stop)
        reference = self.sound.reference
        return gate.framed(
            prefix + self.sound.cancelled[start:stop] + suffix,
            prefix + self.sound.capture[start:stop] + suffix,
            None if reference is None else reference[first:after],
            self.rate, self.channels,
        )

    def offset(self, at: Instant | None) -> int:
        if at is None:
            return 0
        return min(len(self.sound.cancelled), max(0, 2 * self.channels * samples_before(self.at, at, self.rate)))

    def reaches(self, at: Instant) -> bool:
        return self.at + len(self.sound.cancelled) / (2 * self.channels * self.rate) >= at


class FloorControl:
    """The sole owner of the gate and of where the user is: the triggers' moves write the gate, each input's
    capture is framed under it, and the pipeline receives the writes and the frames in one order; and whether the user
    can see a screen there, which the place they talk from sets and they can switch by voice."""

    # [LAW:no-shared-mutable-globals] the gate lives here once: the loop writes it, and each input's capture reads it on
    # whichever thread it runs. `lock` makes each critical section atomic: a write, from the gate it steps from to the
    # `GateWritten` it enqueues, and a read, with the frame it enqueues. A test passes its own lock to observe when a
    # write waits on a read.
    def __init__(
        self, clock: Clock, record: Record, lock: Callable[[], AbstractContextManager[object]] = threading.Lock
    ) -> None:
        self._clock = clock
        self._gate = Gate()
        self._desk_since: Instant | None = None
        self._desk_source: object | None = None
        self._desk_releases: deque[_DeskRelease] = deque()
        self._call_end: asyncio.Future[None] | None = None
        self._modality: Modality = modality_at(self._gate.place)
        self._record = record
        # Who is told as the gate opens and ends a turn, however it came to.
        self._departing: Callable[[ReplyTo], None] | None = None
        self._desk_capture: Callable[[int, Instant | None], None] | None = None
        self._watchers: list[Callable[[GateOpened | GateEnded], None]] = []
        # [LAW:no-ambient-temporal-coupling] the pipeline's input, in the order the gate was written and read: each
        # write as it is made, and each frame behind every write made before its gate was read, on whichever thread.
        self._lock = lock()
        self._frames: ThreadsafeQueue[GateWritten | GatedAudio | _DeskRelease] = ThreadsafeQueue()

    def captured(
        self,
        place: Place,
        audio: bytes,
        capture: bytes,
        reference: ReferenceFrames,
        sample_rate: int,
        num_channels: int,
        *,
        at: Instant | None = None,
        source: object | None = None,
    ) -> Framed | None:
        """Report that `place`'s microphone captured a buffer. Where hands is at `place`, the buffer is framed under the
        current gate and enqueued behind every gate write before it, and the frame comes back with that gate; elsewhere,
        None. Callable from either thread.

        [LAW:single-enforcer] the one place that decides which input the pipeline receives."""
        with self._lock:
            if source is not None and source is not self._desk_source:
                return None
            gate = self._gate
            offset = 0
            if place == "desk" and at is not None:
                buffer = _DeskBuffer(Sound(audio, capture, reference), at, sample_rate, num_channels)
                while self._desk_releases:
                    release = self._desk_releases[0]
                    start = max(offset, buffer.offset(release.since))
                    offset = buffer.offset(release.at)
                    tail = buffer.between(release.before, start, offset)
                    if tail is not None:
                        release.audio.put(tail)
                    if not buffer.reaches(release.at):
                        break
                    self._finish_release()
                if not gate.hears(place):
                    return None
                # Suppress old audio at both the clip and detector handoffs.
                offset = max(offset, buffer.offset(self._desk_since))
                frame = buffer.between(gate, offset, len(audio))
                if frame is None:
                    return None
            elif gate.hears(place):
                frame = gate.framed(audio, capture, reference, sample_rate, num_channels)
            else:
                return None
            self._frames.put(frame)
            return Framed(gate, frame, offset)

    def _finish_release(self) -> None:
        """Under the floor lock, deliver the end once and resume the pipeline's gate writes."""
        self._desk_releases.popleft().audio.put(None)

    def _release_expired(self, turn: TurnId) -> None:
        with self._lock:
            if not self._desk_releases or self._desk_releases[0].before.turn != turn:
                return
            release = self._desk_releases[0]
            self._finish_release()
        # [LAW:nothing-unseen] A stalled input cannot prevent the user's turn from being submitted.
        ended("microphone.release_expired", self._record, begun(self._clock), None,
              turn=turn, released_at=release.at, wait_limit_s=DESK_RELEASE_LIMIT)

    def desk_source(self, source: object | None) -> None:
        """Replace the desk input and finish any clip waiting for the outgoing device."""
        with self._lock:
            while self._desk_releases:
                self._finish_release()
            self._desk_source = source

    async def frames(self) -> AsyncGenerator[GateWritten | GatedAudio]:
        """The pipeline's gate writes and audio in capture order. Consumed once."""
        async with aclosing(self._frames.consume()) as frames:
            async for frame in frames:
                if isinstance(frame, _DeskRelease):
                    # Later gate writes and phone audio have their usual place in the
                    # main queue while the previous clip gets its final desk samples.
                    async with aclosing(frame.audio.consume()) as tail:
                        async for samples in tail:
                            if samples is None:
                                break
                            yield samples
                    yield frame.end
                else:
                    yield frame

    def close_frames(self) -> None:
        """Release audio once pipeline input has stopped, even if it never began reading."""
        self.desk_source(None)
        self._frames.close()

    def on_departure(self, departing: Callable[[ReplyTo], None]) -> None:
        """Retire the previous listener's spoken choices only when the microphone actually moves."""
        self._departing = departing

    def on_desk_capture(self, capture: Callable[[int, Instant | None], None]) -> None:
        """Remember what the listener heard when this turn began gathering audio."""
        self._desk_capture = capture

    def watch(self, told: Callable[[GateOpened | GateEnded], None]) -> None:
        """Have `told` called with each turn the gate opens and ends, as it does, in order."""
        self._watchers.append(told)

    def move(self, move: Beginning, by: Trigger, *, captured_at: Instant | None = None) -> tuple[Move, ...]:
        """Report that `by` made `move`, and get back the moves the gate made, in order, to cue and tell: the desk's trigger
        and the phone's button and wake call this."""
        previous = self._gate
        moves = self._become(
            lambda gate: gate.step(move, by), "listening mode" if move in ("listen", "deafen") else by, captured_at
        )
        # [LAW:no-ambient-temporal-coupling] A hold taking over an armed voice recording
        # keeps the audio already captured and the decisions available at its first sample.
        # Taking the desk back from a call can start a turn directly, with no earlier desk arm.
        if self._desk_capture is not None and place_of(by) == "desk" and (
            ("arm" in moves and previous.state != "arming") or ("start" in moves and previous.place == "phone")
        ):
            self._desk_capture(self._gate.turn, captured_at)
        return moves

    def end(
        self, turn: TurnId, how: Ending, by: Trigger, *, released_at: Instant | None = None
    ) -> tuple[Move, ...]:
        """Report that `by` ended turn `turn`, `how`, and get back the moves the gate made. A verdict, a limit or an ask is
        decided while the gate moves on, and one that comes after the turn is over ends nothing of the turn after it. What
        also ends a clip is the gate's own move: a hand's start over another's, a place going deaf, a call."""
        return self._become(
            lambda gate: gate.step(how, by) if gate.turn == turn else ((), gate), by, released_at=released_at
        )

    def go(self, to: Place, call: ClientCall | None = None, *, client_recognizes: bool = False) -> None:
        """Report that a call has come, `to` the phone, or gone, `to` the desk. A clip it sends is told to the watchers; no
        tone follows it, for the call it would sound to is gone or not the one hands was at."""
        previous = self._gate.phone_call
        self._become(lambda gate: gate.called(to, call, client_recognizes=client_recognizes), "call")
        if previous != self._gate.phone_call and self._call_end is not None:
            self._call_end.set_result(None)
            self._call_end = None

    def when_gone(self, call: ClientCall) -> asyncio.Future[None]:
        """Completes on departure even if another call from the same device immediately replaces it."""
        if call != self._gate.phone_call:
            gone: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            gone.set_result(None)
            return gone
        if self._call_end is None:
            self._call_end = asyncio.get_running_loop().create_future()
        return self._call_end

    def switch(self, to: Modality) -> None:
        """Report that the user asked to be taken as `to` from now on, until hands next moves between the desk and the phone."""
        self._modality = to

    def _become(
        self, step: Callable[[Gate], tuple[tuple[Move, ...], Gate]], by: Cause, at: Instant | None = None,
        *, released_at: Instant | None = None,
    ) -> tuple[Move, ...]:
        """Write the gate `step` produces from the current one, and return the moves it made."""
        # [LAW:no-ambient-temporal-coupling] reading the gate, stepping it, storing the result and enqueuing its
        # `GateWritten` are one critical section: a buffer framed on the capture thread is framed wholly before or
        # wholly after the write, and delivered on the same side of it. What follows the lock runs in write order only
        # because every write runs on the loop, where the watchers are told.
        with self._lock:
            before = self._gate
            moves, gate = step(before)
            # A key can take over an open voice turn without changing its opener.
            # In either case, delayed audio from that turn is not the next turn's pre-roll.
            released = isinstance(before.position, Arming | Open) and isinstance(gate.position, Resting)
            opened = before.state == "up" and gate.state != "up"
            desk_since = self._desk_since
            if gate.place == "desk" and (before.place != "desk" or opened or released):
                boundary = released_at if released_at is not None else at
                self._desk_since = self._clock.now() if boundary is None else boundary
            self._gate = gate
            written = GateWritten(gate=gate)
            if released_at is not None and released and before.place == gate.place == "desk" and self._desk_source is not None:
                # [LAW:no-ambient-temporal-coupling] The floor changes now. The pipeline
                # receives the final in-flight samples ahead of the end of the clip.
                release = _DeskRelease(released_at, before, desk_since, written, ThreadsafeQueue())
                self._desk_releases.append(release)
                self._frames.put(release)
                _ = self._clock.call_at(
                    self._clock.now() + DESK_RELEASE_LIMIT, lambda: self._release_expired(before.turn)
                )
            else:
                self._frames.put(written)
        # A call can connect while a desk press still owns the floor. Only relinquishing it
        # ends that listener's review, before announcing a turn on the other device.
        if self._departing and before.listener is not None and before.listener != gate.listener:
            self._departing(before.listener)
        # [LAW:one-source-of-truth] the moves are the gate's only account of what it did: whoever follows a turn is told
        # from them, in the order the gate made them, and keeps no copy of its own that could outlive the turn.
        number = len(before.ended)
        for move in moves:
            match move:
                case "stop" | "drop" | "timeout":
                    self._tell(GateEnded(TurnId(number), move, by))
                    number += 1
                case "start":
                    self._tell(GateOpened(TurnId(number), gate.opened, self._clock.now()))
                case "arm" | "disarm" | "listen" | "deafen":
                    pass
        # [LAW:nothing-unseen] the one writer of the gate writes each change of the phone's listening mode as one
        # `phone.mode_changed` event, whichever made it: the page's word, or the call that came or went.
        if gate.phone_mode != before.phone_mode:
            ended(
                "phone.mode_changed",
                self._record,
                begun(self._clock),
                None,
                was=before.phone_mode,
                now=gate.phone_mode,
                by=by,
            )
        # [LAW:nothing-unseen] the one writer of the gate writes each move of the place as one `place.moved` event,
        # whichever trigger made it: from where to where, what made it, and whether a clip open at the place it left was
        # sent.
        if gate.place != before.place:
            # [LAW:one-source-of-truth] the way the user talks sets the modality, so a move sets it in the same write.
            self._modality = modality_at(gate.place)
            ended(
                "place.moved",
                self._record,
                begun(self._clock),
                None,
                before=before.place,
                after=gate.place,
                by=by,
                sent="sent" in gate.ended[len(before.ended) :],
            )
        return moves

    def _tell(self, told: GateOpened | GateEnded) -> None:
        for watcher in self._watchers:
            watcher(told)

    @property
    def gate(self) -> Gate:
        return self._gate

    @property
    def modality(self) -> Modality:
        return self._modality

    @property
    def opened(self) -> Trigger:
        """The trigger that opened the last turn, as it opened it: a trigger switched since does not rewrite it."""
        return self._gate.opened
