"""The phone served: the driver that follows each turn the page's wake word opens, with a turn detector of its own.

A wake the page heard opens a turn made by no hand (`hands.voice.phone`), and the gate says so (`FloorControl.watch`). The
turn then ends by the rules of any turn the voice opened (`hands.voice.voiceturn`, the work around the models being
`hands.voice.turnlife`), which the desk runs on the room: Smart Turn's verdict, the silence past it, the limit, or, for a wake
nothing was asked after, being thrown away.

The driver owns only how that turn ends. [LAW:one-source-of-truth] The gate owns the turn: the driver follows the one it is
told the gate opened for a wake, hears the phone's audio from then on (never the second the page sent before the wake,
which was captured with the gate at rest), and stops following it when told the gate ended it, whatever ended it: a press,
the listening mode going off, a hand at the desk, the call; or at once when its own rules end it, which ask the gate
to, naming the turn.
"""

from collections import deque
from collections.abc import Callable, Coroutine
from typing import Protocol

from hands.clock import Clock
from hands.sessions.channel import Incoming
from hands.sessions.wide import Begun, WideEvent, begun, ended
from hands.voice.floorcontrol import Cause, Ending, FloorControl, Framed, GateEnded, GateOpened, Move, fate_of
from hands.voice.trigger import PHONE_WAKE
from hands.voice.turnlife import Life, TurnDetector, TurnEvents
from hands.voice.voiceturn import Ended, Going, Judging, Told, Turn, Waiting, step


class Phoned(Protocol):
    """The phone, as the driver follows it: the audio it gives the pipeline, each frame with the gate it was captured under,
    and the moves the gate made that its tones and words follow."""

    def follow(self, heard: Callable[[Framed], None]) -> None: ...

    def took(self, taken: tuple[Move, ...]) -> None: ...


def drive(
    clock: Clock,
    floor_control: FloorControl,
    phone: Phoned,
    turn_detector: TurnDetector,
    emit: Callable[[WideEvent], None],
) -> Coroutine[None, None, None]:
    """Follow every turn a wake opens on the phone until cancelled, in the order things happen: the gate's word of a turn
    opening and ending, the phone's audio, and what the turn's life tells of the turn, so a verdict is stepped as it is given,
    ahead of the audio heard while Smart Turn thought, and ends the turn it judged and no other.

    [LAW:no-ambient-temporal-coupling] the gate and the phone are followed from here, as it is called, so a wake that comes
    before the returned coroutine first runs is still followed."""
    events = TurnEvents[Framed | GateOpened | GateEnded | Told]("phone")
    floor_control.watch(events.put_nowait)
    phone.follow(events.put_nowait)
    return _follow(clock, floor_control, phone, turn_detector, emit, events)


async def _follow(
    clock: Clock,
    floor_control: FloorControl,
    phone: Phoned,
    turn_detector: TurnDetector,
    emit: Callable[[WideEvent], None],
    events: TurnEvents[Framed | GateOpened | GateEnded | Told],
) -> None:
    # What has been told and is yet to be stepped, in the order it is stepped.
    heard: deque[Told] = deque()
    pending: Incoming[Framed | GateOpened | GateEnded | Told] = events
    life = Life(clock, turn_detector, events.put_nowait, heard.appendleft, emit, "phone")
    # The turn a wake opened, while it is open, and when it opened, for its event.
    turn: Turn | None = None
    opened: Begun = begun(clock)

    def closed(move: Ending, by: Cause) -> None:
        # [LAW:nothing-unseen] each turn followed is one event: how it ended, by which move, and what ended it where the gate did.
        nonlocal turn
        life.moved(turn, None)
        ended("phone.turn", emit, opened, None, how=fate_of(move), move=move, ended_by=by)
        turn = None

    try:
        while True:
            events.check()
            each = heard.popleft() if heard else await pending.get()
            match each:
                case GateOpened(turn=number, by=by, at=at) if by == PHONE_WAKE:
                    turn, opened = Waiting(number, at), begun(clock)
                    life.moved(None, turn)
                case GateOpened():
                    pass
                case GateEnded(turn=number, move=move, by=by) if turn is not None and turn.id == number:
                    closed(move, by)
                case GateEnded():
                    pass
                case Framed(gate=gate, frame=frame) if turn is not None and gate.turn_open and gate.turn == turn.id:
                    # Audio of the turn the gate has open for the wake, and no other: what was captured before it opened, with the
                    # gate at rest, is the clip's and not the driver's. [LAW:one-source-of-truth] the gate each frame was
                    # captured under decides, however late the frame reaches the driver.
                    heard.extend((await life.hear(frame.audio, True, turn)).told())
                case Framed():
                    pass
                case told if turn is not None:
                    match step(turn, told):
                        case Going(turn=going):
                            life.moved(turn, going)
                            turn = going
                        case Judging(turn=judged):
                            await life.judge(judged)
                        case Ended(how=how, of=of):
                            moves = floor_control.end(of, how, PHONE_WAKE)
                            phone.took(moves)
                            # The gate has ended the turn as it was asked to, and the driver follows it no further: what is queued
                            # of it, and the echo of the gate's word, find no turn. A refused ask means the gate ended the turn first,
                            # and its word, already queued, closes it.
                            if moves:
                                closed(how, PHONE_WAKE)
                case _:
                    # A deadline or a verdict of a turn the gate has ended.
                    pass
    finally:
        events.close()
        # [LAW:nothing-unseen] a turn still followed as the driver stops is still one event, ended by the driver's stop.
        if turn is not None:
            ended("phone.turn", emit, opened, None, "the driver stopped with the turn open", ended_by="stop")
