"""The push-to-talk decisions, with no pipeline and no audio device."""

import itertools
import threading
from contextlib import aclosing
from typing import Literal, cast, get_args

import pytest
from conftest import Contended, events

from hands.core.place import ClientCall, Place
from hands.sessions.audit import Entry
from hands.virtualclock import VirtualClock
from hands.voice.clips import Fate
from hands.voice.clips import Trigger as TriggerType
from hands.voice.floorcontrol import (
    DESK_RELEASE_LIMIT,
    Arming,
    Beginning,
    Ending,
    FloorControl,
    Framed,
    Gate,
    GatedAudio,
    GateEnded,
    GateOpened,
    GateWritten,
    Move,
    Open,
    Position,
    Resting,
)
from hands.voice.tools import modality_tool
from hands.voice.trigger import Trigger, by_hand, place_of
from hands.voice.voiceturn import TurnId

LOUD = b"\x7f\x7f" * 160
SILENCE = b"\x00\x00" * 160

DESK: frozenset[Place] = frozenset({"desk"})
PHONE: frozenset[Place] = frozenset({"phone"})
TRIGGERS = cast(tuple[Trigger, ...], get_args(TriggerType))
MOVES = cast(tuple[Move, ...], (*get_args(Beginning), *get_args(Ending)))


def test_starts_up_and_silent() -> None:
    gate = Gate()
    assert gate.state == "up"
    assert gate.audible(LOUD) == SILENCE


def test_a_started_turn_is_heard() -> None:
    gate = Gate().after("start", "push-to-talk")
    assert gate.audible(LOUD) == LOUD


@pytest.mark.parametrize("ended", ["stop", "drop", "timeout"])
def test_an_ended_turn_is_silence_of_the_same_length(ended: Move) -> None:
    gate = Gate().after("start", "push-to-talk").after(ended, "push-to-talk")
    assert gate.audible(LOUD) == SILENCE


def test_a_press_is_heard_before_it_means_talk_and_silence_once_it_is_shift() -> None:
    assert Gate().after("arm", "push-to-talk").audible(LOUD) == LOUD
    assert Gate().after("arm", "push-to-talk").after("disarm", "push-to-talk").audible(LOUD) == SILENCE


def test_every_turn_is_counted_sent_or_thrown_away_and_the_gate_rests_after_either() -> None:
    assert Gate().after("start", "push-to-talk").after("stop", "push-to-talk") == Gate(
        Resting("push-to-talk"), "desk", ended=("sent",)
    )
    assert Gate().after("start", "push-to-talk").after("drop", "push-to-talk") == Gate(
        Resting("push-to-talk"), "desk", ended=("dropped",)
    )
    assert Gate().after("start", "push-to-talk").after("timeout", "push-to-talk") == Gate(
        Resting("push-to-talk"), "desk", ended=("sent",)
    )  # sent, as it stood
    # A turn ended and the next opened before a frame is captured: the count says the first was sent.
    assert Gate().after("start", "push-to-talk").after("stop", "push-to-talk").after("arm", "push-to-talk").after(
        "start", "push-to-talk"
    ) == Gate(Open("push-to-talk"), "desk", ended=("sent",))


def test_a_desk_in_conversation_mode_is_heard_between_turns_and_each_turn_ends_back_to_listening() -> None:
    in_conversation = Gate().after("listen", "conversation mode")
    assert (in_conversation.state, in_conversation.listening, in_conversation.turn_open) == ("listening", DESK, False)
    assert in_conversation.audible(LOUD) == LOUD
    turn = in_conversation.after("arm", "conversation mode").after("start", "conversation mode")
    assert turn.turn_open
    assert turn.after("stop", "conversation mode").state == "listening"
    assert in_conversation.after("arm", "conversation mode").after("disarm", "conversation mode").state == "listening"
    # And listens on; the turn the limit sent was opened by the voice.
    assert turn.after("timeout", "conversation mode") == Gate(
        Resting("conversation mode"), "desk", DESK, ended=("sent",)
    )


@pytest.mark.parametrize(
    ("position", "after"),
    [
        (Resting("push-to-talk"), "up"),
        (Arming("push-to-talk", "push-to-talk"), "arming"),
        (Open("push-to-talk"), "down"),
    ],
)
def test_deafening_stops_the_desk_listening_and_leaves_a_hands_press_or_turn_to_end_as_it_ends(
    position: Position, after: str
) -> None:
    gate = Gate(position, "desk", DESK).after("deafen", "conversation mode")
    assert (gate.state, gate.listening, gate.position) == (after, frozenset(), position)


@pytest.mark.parametrize(
    ("voice", "place"), [("wake word", "desk"), ("conversation mode", "desk"), ("phone wake word", "phone")]
)
def test_a_place_going_deaf_sends_the_clip_its_voice_has_open_and_lets_go_of_the_press_it_armed(
    voice: Trigger, place: Place
) -> None:
    listening = Gate(Resting("push-to-talk"), place, frozenset({place}))
    turn = listening.after("arm", voice).after("start", voice)
    assert turn.took("deafen", voice) == ("stop", "deafen")
    assert turn.after("deafen", voice) == Gate(Resting(voice), place, frozenset(), ended=("sent",))
    armed = listening.after("arm", voice)
    assert armed.took("deafen", voice) == ("disarm", "deafen")
    assert armed.after("deafen", voice) == Gate(Resting("push-to-talk"), place, frozenset())


def test_each_place_listens_by_its_own_listening_mode_and_neither_moves_the_other() -> None:
    desk_listens = Gate().after("listen", "wake word")
    # The desk at its wake word and the phone at off: the gate rests at up while hands is at the phone, at listening back at the desk.
    at_the_phone = desk_listens.moved("phone")
    assert (at_the_phone.state, at_the_phone.audible(LOUD), at_the_phone.listening) == ("up", SILENCE, DESK)
    assert at_the_phone.after("start", "phone push-to-talk").after("stop", "phone push-to-talk").state == "up"
    assert at_the_phone.moved("desk").state == "listening"
    # And the reverse: the phone listening, the desk not.
    phone_listens = Gate().moved("phone").after("listen", "phone wake word")
    assert (phone_listens.state, phone_listens.audible(LOUD), phone_listens.phone_mode) == (
        "listening",
        LOUD,
        "wake word",
    )
    assert phone_listens.moved("desk").state == "up"
    # Either listens on its own, wherever hands is.
    assert Gate().moved("phone").after("listen", "wake word").state == "up"
    assert Gate().after("listen", "phone wake word").state == "up"
    assert Gate().after("listen", "phone wake word").moved("phone").state == "listening"


def test_a_call_that_comes_or_goes_leaves_the_phone_not_listening_and_the_gate_follows() -> None:
    gate = Gate().moved("phone").after("listen", "phone wake word")
    assert (gate.state, gate.at_phone) == ("listening", "wake word")
    # A call coming where hands already is: the phone's listening mode is the call's, so it starts off, and the gate at rest says so.
    moves, again = gate.called("phone")
    assert (moves, again.state, again.listening, again.refusal("phone wake word"), again.at_phone) == (
        (),
        "up",
        frozenset(),
        "deaf",
        "off",
    )
    # Going: hands is at the desk, and the desk's own listening is untouched.
    assert Gate(Resting("push-to-talk"), "phone", DESK | PHONE).called("desk") == (
        (),
        Gate(Resting("push-to-talk"), "desk", DESK),
    )


def test_a_turn_opened_at_the_other_place_moves_the_gate_there() -> None:
    gate = Gate().after("start", "phone push-to-talk")
    assert (gate.state, gate.place) == ("down", "phone")
    assert gate.hears("phone")
    assert not gate.hears("desk")


@pytest.mark.parametrize("move", ["arm", "disarm", "stop", "drop", "timeout"])
def test_the_other_place_cannot_touch_a_turn_but_by_opening_one(move: Move) -> None:
    # A Shift typed at the desk while the user talks on the phone.
    on_the_phone = Gate().after("start", "phone push-to-talk")
    assert on_the_phone.after(move, "push-to-talk") == on_the_phone
    assert on_the_phone.took(move, "push-to-talk") == ()


def test_leaving_a_place_mid_clip_sends_the_clip_as_it_stands() -> None:
    assert Gate().after("start", "phone push-to-talk").moved("desk") == Gate(
        Resting("phone push-to-talk"), "desk", ended=("sent",)
    )
    assert Gate().after("arm", "push-to-talk").moved("phone") == Gate(
        Resting("push-to-talk"), "phone"
    )  # no turn open, so none sent
    assert Gate().moved("phone") == Gate(Resting("push-to-talk"), "phone")
    assert Gate(Open("phone push-to-talk"), "phone").moved("phone") == Gate(Open("phone push-to-talk"), "phone")


@pytest.mark.parametrize(
    "held",
    [
        Gate(Arming("push-to-talk", "push-to-talk"), "desk"),
        Gate().after("start", "push-to-talk"),
        Gate(Resting("push-to-talk"), "desk", DESK).after("arm", "wake word").after("start", "wake word"),
    ],
)
def test_a_call_that_comes_never_cuts_off_a_press_or_a_clip_at_the_desk(held: Gate) -> None:
    # The page called again by itself while the user talks at the desk: hands stays, and the phone's first press takes it.
    assert held.called("phone") == ((), held)
    assert held.called("phone")[1].after("start", "phone push-to-talk").place == "phone"


def test_a_call_that_goes_sends_its_clip_and_one_that_comes_to_a_quiet_desk_takes_hands() -> None:
    assert Gate().after("start", "phone push-to-talk").called("desk") == (
        ("stop",),
        Gate(Resting("phone push-to-talk"), "desk", ended=("sent",)),
    )
    assert Gate().after("listen", "wake word").called("phone") == ((), Gate(Resting("push-to-talk"), "phone", DESK))
    # A press at the place a call leaves is let go, and the gate says so.
    assert Gate(Arming("phone wake word", "push-to-talk"), "phone", PHONE).called("desk") == (
        ("disarm",),
        Gate(Resting("push-to-talk"), "desk"),
    )


def test_every_move_of_the_place_is_recorded_once_by_what_made_it() -> None:
    recorded: list[Entry] = []
    floor_control = FloorControl(VirtualClock(), recorded.append)
    floor_control.move("arm", "push-to-talk")
    floor_control.move("start", "push-to-talk")
    floor_control.go("phone")  # a call arrives while the user talks at the desk: hands stays for the clip
    floor_control.move("start", "phone push-to-talk")
    floor_control.end(floor_control.gate.turn, "stop", "phone push-to-talk")
    floor_control.go("desk")
    assert [move.facts for move in events(recorded, "place.moved")] == [
        {"before": "desk", "after": "phone", "by": "phone push-to-talk", "sent": True},
        {"before": "phone", "after": "desk", "by": "call", "sent": False},
    ]
    assert all(move.outcome == "ok" for move in events(recorded, "place.moved"))
    assert len(recorded) == 2


@pytest.mark.parametrize("held", [Arming("push-to-talk", "push-to-talk"), Open("push-to-talk")])
def test_a_hand_at_the_other_place_takes_hands_there_and_sends_the_clip_open_where_it_was(held: Position) -> None:
    # Right Shift held at the desk, and the phone's button pressed: the user's hand is at the phone now.
    gate = Gate(held, "desk")
    sent = isinstance(held, Open)
    assert gate.took("start", "phone push-to-talk") == (("stop", "start") if sent else ("disarm", "start"))
    assert gate.after("start", "phone push-to-talk") == Gate(
        Open("phone push-to-talk"), "phone", ended=("sent",) if sent else ()
    )
    recorded: list[Entry] = []
    floor_control = FloorControl(VirtualClock(), recorded.append)
    floor_control.move("start", "phone push-to-talk")
    assert floor_control.move("start", "push-to-talk") == ("stop", "start")
    assert events(recorded, "place.moved")[-1].facts == {
        "before": "phone",
        "after": "desk",
        "by": "push-to-talk",
        "sent": True,
    }


@pytest.mark.parametrize("voice", ["conversation mode", "wake word", "phone wake word"])
def test_a_voice_never_takes_hands_to_its_place(voice: Trigger) -> None:
    # Anyone's or nobody's: the TV, or a wake word said in the room while the user talks on the other place.
    other: Place = "phone" if place_of(voice) == "desk" else "desk"
    hand: Trigger = "phone push-to-talk" if other == "phone" else "push-to-talk"
    for there in (Gate(Open(hand), other), Gate(Resting(hand), other)):
        assert there.took("start", voice) == ()
        assert there.after("start", voice) == there


@pytest.mark.parametrize(("voice", "hand"), [("wake word", "push-to-talk"), ("phone wake word", "phone push-to-talk")])
def test_a_voice_arms_only_where_hands_is_and_listens_with_nothing_pressed_or_open(
    voice: Trigger, hand: Trigger
) -> None:
    place = place_of(voice)
    listening = Gate(Resting("push-to-talk"), place, frozenset({place}))
    armed = listening.after("arm", voice)
    assert (listening.refusal(voice), armed.state, armed.after("start", voice).state) == (None, "arming", "down")
    # Deaf, or with a press or a turn open, the voice arms nothing, and the gate says why.
    for refused, why in (
        (Gate(Resting("push-to-talk"), place), "deaf"),
        (armed, "busy"),
        (Gate(Arming(hand, "push-to-talk"), place), "busy"),
        (Gate(Open(hand), place), "busy"),
    ):
        assert (refused.refusal(voice), refused.took("arm", voice), refused.after("arm", voice)) == (why, (), refused)
    other: Place = "phone" if place == "desk" else "desk"
    assert Gate(Resting("push-to-talk"), other, frozenset({place})).refusal(voice) == "elsewhere"


@pytest.mark.parametrize(("voice", "hand"), [("wake word", "push-to-talk"), ("phone wake word", "phone push-to-talk")])
def test_a_voice_starts_only_what_it_armed(voice: Trigger, hand: Trigger) -> None:
    place = place_of(voice)
    listening = Gate(Resting("push-to-talk"), place, frozenset({place}))
    # What nobody armed, what a hand armed, and a hand's open clip: none is the voice's to start.
    for unarmed in (
        listening,
        listening.after("arm", hand),
        Gate(Resting("push-to-talk"), place),
        Gate(Open(hand), place),
    ):
        assert unarmed.took("start", voice) == ()
        assert unarmed.after("start", voice) == unarmed
    if place == "desk":
        assert listening.after("arm", "conversation mode").took("start", voice) == ()


@pytest.mark.parametrize(("voice", "hand"), [("wake word", "push-to-talk"), ("phone wake word", "phone push-to-talk")])
def test_a_hands_arm_or_start_sends_the_clip_another_trigger_has_open_and_a_hands_own_goes_on(
    voice: Trigger, hand: Trigger
) -> None:
    place = place_of(voice)
    wake = Gate(Resting("push-to-talk"), place, frozenset({place})).after("arm", voice).after("start", voice)
    taken = wake.after("start", hand)
    assert wake.took("start", hand) == ("stop", "start")
    assert (taken.position, taken.ended, taken.turn) == (Open(hand), ("sent",), wake.turn + 1)
    # The voice's own end now ends nothing, and the hand's ends its clip.
    assert (taken.took("stop", voice), taken.took("stop", hand)) == ((), ("stop",))
    # The same trigger's press over its own clip goes on with it.
    assert taken.took("start", hand) == ()
    assert taken.after("start", hand) == taken
    # A press over the voice's clip sends it, then arms.
    pressed = wake.after("arm", hand)
    assert (wake.took("arm", hand), pressed.position, pressed.ended) == (
        ("stop", "arm"),
        Arming(hand, voice),
        ("sent",),
    )
    # A hand's press takes the arming a voice made, which the voice then cannot start.
    armed = Gate(Resting("push-to-talk"), place, frozenset({place})).after("arm", voice).after("arm", hand)
    assert (armed.position, armed.took("start", voice)) == (Arming(hand, "push-to-talk"), ())
    # The gate says it let go of the voice's press, and a hand over its own press lets go of nothing.
    voice_armed = Gate(Resting("push-to-talk"), place, frozenset({place})).after("arm", voice)
    assert (voice_armed.took("arm", hand), voice_armed.took("start", hand)) == (("disarm", "arm"), ("disarm", "start"))
    assert Gate().after("arm", "push-to-talk").took("start", "push-to-talk") == ("start",)


def test_a_disarm_lets_go_only_of_the_press_it_belongs_to() -> None:
    armed = Gate().after("arm", "push-to-talk")
    assert armed.took("disarm", "push-to-talk") == ("disarm",)
    assert Gate(Arming("phone push-to-talk", "push-to-talk"), "desk").took("disarm", "push-to-talk") == ()
    assert Gate(Open("push-to-talk"), "desk").took("disarm", "push-to-talk") == ()
    assert Gate().took("disarm", "push-to-talk") == ()


def test_a_clip_is_ended_by_the_trigger_that_opened_it_once() -> None:
    wake = (
        Gate(Resting("push-to-talk"), "phone", PHONE).after("arm", "phone wake word").after("start", "phone wake word")
    )
    for ender in ("phone push-to-talk", "push-to-talk", "wake word"):
        for how in get_args(Ending):
            assert wake.after(how, ender) == wake
    sent = wake.after("stop", "phone wake word")
    assert sent.turn == wake.turn + 1
    assert sent.took("stop", "phone wake word") == ()


@pytest.mark.parametrize("ending", ["stop", "timeout"])
def test_the_end_of_a_clip_the_gate_already_sent_ends_nothing_more(ending: Move) -> None:
    # The phone's clip was sent as push-to-talk took hands to the desk, and the phone's button now comes up.
    taken = Gate(Open("phone push-to-talk"), "phone").after("start", "push-to-talk")
    assert taken.took(ending, "phone push-to-talk") == ()
    assert taken.after(ending, "phone push-to-talk") == taken
    # And at the desk, a clip sent ends nothing more as push-to-talk is let go.
    sent = Gate(Resting("push-to-talk"), "desk", ended=("sent",))
    assert sent.took(ending, "push-to-talk") == ()
    assert sent.took("arm", "push-to-talk") == ("arm",)


def test_the_gate_says_what_it_made_of_a_move_in_the_order_it_made_it() -> None:
    wake = Gate(Resting("push-to-talk"), "desk", DESK).after("arm", "wake word").after("start", "wake word")
    assert wake.took("arm", "push-to-talk") == ("stop", "arm")
    assert wake.took("start", "phone push-to-talk") == ("stop", "start")
    assert Gate(Open("push-to-talk"), "desk").took("start", "phone push-to-talk") == ("stop", "start")
    assert Gate().took("start", "push-to-talk") == ("start",)
    assert Gate().took("stop", "push-to-talk") == ()


def _reachable() -> list[Gate]:
    """Every gate the moves can make: each position at each place, every set of places that listens, and a turn or none ended."""
    out: list[Gate] = []
    places: tuple[Place, ...] = ("desk", "phone")
    listenings: tuple[frozenset[Place], ...] = (frozenset(), DESK, PHONE, DESK | PHONE)
    endeds: tuple[tuple[Fate, ...], ...] = ((), ("sent",))
    for place, listening, ended in itertools.product(places, listenings, endeds):
        here: list[Trigger] = [trigger for trigger in TRIGGERS if place_of(trigger) == place]
        positions: list[Position] = [Resting("push-to-talk"), Resting("phone push-to-talk")]
        positions += [Arming(by, "push-to-talk") for by in here] + [Open(by) for by in here]
        out += [Gate(position, place, listening, ended) for position in positions]
    return out


@pytest.mark.parametrize("gate", _reachable())
def test_no_move_by_any_trigger_loses_a_turn_makes_a_clip_two_triggers_or_lets_a_voice_take_a_hands(gate: Gate) -> None:
    for move, by in itertools.product(MOVES, TRIGGERS):
        moves, after = gate.step(move, by)
        context = (gate, move, by, after)
        grew = len(after.ended) - len(gate.ended)
        # The record only grows, by the turns the moves ended, and each ending move is one of them.
        assert after.ended[: len(gate.ended)] == gate.ended, context
        assert grew in (0, 1), context
        assert grew == sum(1 for made in moves if made in get_args(Ending)), context
        # A turn open before is open after only as the same turn of the same trigger; otherwise it was ended, once.
        match gate.position, after.position:
            case Open(by=was), Open(by=now) if after.turn == gate.turn:
                assert was == now, context
                assert grew == 0, context
            case Open(), _:
                assert grew == 1, context
            case _:
                pass
        # A press is gone only by becoming its presser's clip, or by a disarm the moves say.
        match gate.position:
            case Arming(by=presser) if after.position != gate.position and after.position != Open(presser):
                assert "disarm" in moves, context
            case _:
                pass
        # A clip is open only at the place of the trigger that opened it, and a press only at its presser's.
        match after.position:
            case Open(by=opener) | Arming(by=opener):
                assert place_of(opener) == after.place, context
            case Resting():
                pass
        # Moves name what was made: a start makes the trigger's clip, an arm its press.
        if "start" in moves:
            assert after.position == Open(by), context
        if "arm" in moves:
            assert isinstance(after.position, Arming), context
            assert after.position.by == by, context
        # A voice moves neither the hand's press nor the hand's clip, and starts only what it armed.
        if not by_hand(by):
            match gate.position:
                case Arming(by=presser) | Open(by=presser) if by_hand(presser):
                    assert after.position == gate.position, context
                case _:
                    pass
            if "start" in moves:
                assert gate.position == Arming(by, gate.opened), context
        # The gate at rest follows what listens; it says nothing a place does not.
        assert (after.state == "listening") == (
            isinstance(after.position, Resting) and after.place in after.listening
        ), context


def test_the_gate_tells_those_who_watch_each_turn_it_opens_and_ends_in_order_and_what_ended_it() -> None:
    clock = VirtualClock()
    floor_control = FloorControl(clock, lambda _: None)
    told: list[GateOpened | GateEnded] = []
    floor_control.watch(told.append)
    floor_control.move("start", "push-to-talk")
    floor_control.move("start", "push-to-talk")  # the same trigger's press goes on: one turn
    floor_control.end(floor_control.gate.turn, "stop", "push-to-talk")
    floor_control.move("start", "push-to-talk")
    floor_control.end(floor_control.gate.turn, "drop", "push-to-talk")
    floor_control.move("start", "push-to-talk")
    # A hand at the other place takes hands there and sends the clip open, and a call that goes sends the one it has.
    floor_control.move("start", "phone push-to-talk")
    floor_control.go("desk")
    assert told == [
        GateOpened(TurnId(0), "push-to-talk", 0.0),
        GateEnded(TurnId(0), "stop", "push-to-talk"),
        GateOpened(TurnId(1), "push-to-talk", 0.0),
        GateEnded(TurnId(1), "drop", "push-to-talk"),
        GateOpened(TurnId(2), "push-to-talk", 0.0),
        GateEnded(TurnId(2), "stop", "phone push-to-talk"),
        GateOpened(TurnId(3), "phone push-to-talk", 0.0),
        GateEnded(TurnId(3), "stop", "call"),
    ]
    # A move that opens and ends nothing tells no one.
    floor_control.end(floor_control.gate.turn, "stop", "push-to-talk")
    assert len(told) == 8


def test_a_place_going_deaf_ends_the_turn_its_voice_has_open_as_the_listening_mode_and_the_mode_is_recorded_whoever_changed_it() -> (
    None
):
    recorded: list[Entry] = []
    floor_control = FloorControl(VirtualClock(), recorded.append)
    told: list[GateOpened | GateEnded] = []
    floor_control.watch(told.append)
    floor_control.go("phone")
    floor_control.move("listen", "phone wake word")
    floor_control.move("arm", "phone wake word")
    floor_control.move("start", "phone wake word")
    floor_control.move("deafen", "phone wake word")
    assert told[-1] == GateEnded(TurnId(0), "stop", "listening mode")
    floor_control.move("listen", "phone wake word")
    floor_control.go("desk")  # the call goes: the phone's listening mode is the call's, and goes off with it
    assert [mode.facts for mode in events(recorded, "phone.mode_changed")] == [
        {"was": "off", "now": "wake word", "by": "listening mode"},
        {"was": "wake word", "now": "off", "by": "listening mode"},
        {"was": "off", "now": "wake word", "by": "listening mode"},
        {"was": "wake word", "now": "off", "by": "call"},
    ]


def test_every_turn_the_gate_opens_is_ended_once_before_the_next_opens_whatever_order_things_come_in() -> None:
    # Every sequence of three moves by any trigger, with a call coming or going, from a gate that listens at both places.
    steps: list[tuple[str, Trigger | Place]] = [*itertools.product(MOVES, TRIGGERS), ("go", "phone"), ("go", "desk")]
    for sequence in itertools.product(steps, repeat=3):
        floor_control = FloorControl(VirtualClock(), lambda _: None)
        floor_control.move("listen", "wake word")
        floor_control.move("listen", "phone wake word")
        told: list[GateOpened | GateEnded] = []
        floor_control.watch(told.append)
        for move, by in sequence:
            if move == "go":
                floor_control.go(by)
            elif move in get_args(Ending):
                floor_control.end(floor_control.gate.turn, move, by)
            else:
                floor_control.move(move, by)
        # Openings and endings alternate, numbered as the gate numbers them, and the open one is the last told.
        expected = 0
        open_now = False
        for each in told:
            match each:
                case GateOpened(turn=turn):
                    assert not open_now, (sequence, told)
                    assert turn == expected, (sequence, told)
                    open_now = True
                case GateEnded(turn=turn):
                    assert open_now, (sequence, told)
                    assert turn == expected, (sequence, told)
                    open_now, expected = False, expected + 1
        assert open_now == floor_control.gate.turn_open, (sequence, told)
        assert len(floor_control.gate.ended) == expected, (sequence, told)


def test_the_way_the_user_talks_sets_whether_they_can_see_a_screen() -> None:
    floor_control = FloorControl(VirtualClock(), lambda _: None)
    assert floor_control.modality == "screen"
    floor_control.go("phone")  # a call arrives
    assert floor_control.modality == "audio-only"
    floor_control.move("start", "push-to-talk")  # a turn opened at the desk while the call is up
    assert floor_control.modality == "screen"


def test_a_turn_is_known_by_the_trigger_that_opened_it_until_another_opens() -> None:
    floor_control = FloorControl(VirtualClock(), lambda _: None)
    floor_control.go("phone")  # a call arrives: it opens no turn
    assert floor_control.opened == "push-to-talk"
    floor_control.move("start", "phone push-to-talk")
    floor_control.end(floor_control.gate.turn, "stop", "phone push-to-talk")
    assert floor_control.opened == "phone push-to-talk"
    floor_control.go("desk")
    floor_control.move("arm", "push-to-talk")  # a press still arming opens nothing
    floor_control.move("disarm", "push-to-talk")
    assert floor_control.opened == "phone push-to-talk"
    floor_control.move("start", "push-to-talk")
    assert floor_control.opened == "push-to-talk"


def test_a_switch_by_voice_holds_until_hands_moves_between_the_desk_and_the_phone() -> None:
    floor_control = FloorControl(VirtualClock(), lambda _: None)
    floor_control.switch("audio-only")
    # Turns at the place it was switched at keep it.
    floor_control.move("start", "push-to-talk")
    floor_control.end(floor_control.gate.turn, "stop", "push-to-talk")
    assert floor_control.modality == "audio-only"
    floor_control.go("phone")
    floor_control.switch("screen")
    floor_control.move("start", "phone push-to-talk")
    assert floor_control.modality == "screen"
    floor_control.go("desk")
    assert floor_control.modality == "screen"
    floor_control.go("phone")
    assert floor_control.modality == "audio-only"


def test_an_end_names_the_turn_it_is_for_and_one_for_a_turn_the_gate_has_moved_past_ends_nothing() -> None:
    floor_control = FloorControl(VirtualClock(), lambda _: None)
    floor_control.move("start", "push-to-talk")
    first = floor_control.gate.turn
    assert floor_control.end(first, "stop", "push-to-talk") == ("stop",)
    floor_control.move("start", "push-to-talk")
    # A verdict for the first turn, decided while the gate moved on: it ends nothing of the second.
    assert (floor_control.end(first, "stop", "push-to-talk"), floor_control.gate.turn_open) == ((), True)
    assert floor_control.end(floor_control.gate.turn, "stop", "push-to-talk") == ("stop",)


async def test_set_modality_switches_it_says_so_and_refuses_what_is_neither() -> None:
    floor_control = FloorControl(VirtualClock(), lambda _: None)
    switch = modality_tool(floor_control.switch)
    assert await switch.body(modality="audio-only") == {"modality": "audio-only", "readback": "Okay, audio only."}
    assert floor_control.modality == "audio-only"
    assert await switch.body(modality="screen") == {"modality": "screen", "readback": "Okay, you can see a screen."}
    assert floor_control.modality == "screen"
    assert "error" in await switch.body(modality="video")
    assert floor_control.modality == "screen"


async def frames(floor_control: FloorControl, count: int) -> list[Gate | GatedAudio]:
    """The first `count` items of the pipeline's input from `key`, in order: each audio frame, and the gate of each
    write, since every Pipecat frame carries its own id, so no two compare equal."""
    async with aclosing(floor_control.frames()) as received:
        return [
            written.gate if isinstance(written := await anext(received), GateWritten) else written for _ in range(count)
        ]


def framed(captured: Framed | None) -> Framed:
    """The frame of a buffer captured at the active input."""
    assert captured is not None, "captured where hands is not"
    return captured


def test_delayed_capture_respects_the_press_time_even_when_arming_runs_later() -> None:
    clock = VirtualClock()
    floor = FloorControl(clock, lambda _: None)
    clock.advance_to(2.02)
    floor.move("arm", "push-to-talk", captured_at=2)
    assert floor.captured("desk", LOUD, LOUD, None, 16000, 1, at=1.99) is None
    assert framed(floor.captured("desk", LOUD, LOUD, None, 16000, 1, at=2)).frame.audio == LOUD


def test_a_hold_ending_a_voice_opened_clip_does_not_retrigger_on_its_delayed_tail() -> None:
    clock = VirtualClock()
    floor = FloorControl(clock, lambda _: None)
    floor.move("listen", "conversation mode")
    floor.move("arm", "conversation mode")
    floor.move("start", "conversation mode")
    clock.advance_to(3)
    assert floor.end(floor.gate.turn, "stop", "conversation mode") == ("stop",)
    assert floor.captured("desk", LOUD, LOUD, None, 16000, 1, at=2.945) is None
    assert floor.captured("desk", LOUD, LOUD, None, 16000, 1, at=3) is not None


async def test_a_released_clip_precedes_the_phone_even_if_the_desk_cannot_finish() -> None:
    for retire in ("next sample", "detach", "stalled"):
        await released_before_phone(retire)


async def released_before_phone(retire: Literal["next sample", "detach", "stalled"]) -> None:
    clock = VirtualClock()
    floor = FloorControl(clock, lambda _: None)
    source = object()
    floor.desk_source(source)
    floor.move("arm", "push-to-talk", captured_at=0.02)
    floor.move("start", "push-to-talk")
    clock.advance_to(0.10)
    assert floor.end(floor.gate.turn, "stop", "push-to-talk", released_at=0.10) == ("stop",)
    floor.go("phone", ClientCall("device", "call"))
    floor.move("start", "phone push-to-talk")
    phone = framed(floor.captured("phone", LOUD, LOUD, None, 16000, 1)).frame
    # A pre-press desk buffer that was still queued must never be assigned to the old clip.
    assert floor.captured("desk", LOUD, LOUD, None, 16000, 1, at=0, source=source) is None
    marker = b"\x02\x00" * 160
    assert floor.captured("desk", marker, marker, None, 16000, 1, at=0.08, source=source) is None
    match retire:
        case "next sample":
            assert floor.captured("desk", LOUD, LOUD, None, 16000, 1, at=0.10, source=source) is None
        case "detach":
            floor.desk_source(None)
            assert floor.captured("desk", LOUD, LOUD, None, 16000, 1, at=0.09, source=source) is None
        case "stalled":
            clock.advance_to(0.10 + DESK_RELEASE_LIMIT)

    arm, start, tail, release, routed, opened, received = await frames(floor, 7)
    assert isinstance(arm, Gate)
    assert arm.state == "arming"
    assert isinstance(start, Gate)
    assert start.turn_open
    assert isinstance(tail, GatedAudio)
    assert tail.capture == marker
    assert isinstance(release, Gate)
    assert release.state == "up"
    assert release.turn != start.turn
    assert isinstance(routed, Gate)
    assert routed.place == "phone"
    assert isinstance(opened, Gate)
    assert opened.place == "phone"
    assert opened.turn_open
    assert received is phone


async def test_two_releases_wait_for_their_own_in_flight_audio() -> None:
    clock = VirtualClock()
    floor = FloorControl(clock, lambda _: None)
    source = object()
    floor.desk_source(source)
    clip_endings: list[GateWritten] = []
    for at in (0.1, 0.4):
        clock.advance_to(at)
        floor.move("arm", "push-to-talk", captured_at=at)
        floor.move("start", "push-to-talk")
        clock.advance_to(at + 0.25)
        assert floor.end(floor.gate.turn, "stop", "push-to-talk", released_at=clock.now()) == ("stop",)
    for at, audio in ((0.33, LOUD), (0.63, b"\x02\x00" * 160)):
        _ = floor.captured("desk", audio, audio, None, 16000, 1, at=at, source=source)
    # Advancing past both cutoffs delivers both clips in their original order.
    _ = floor.captured("desk", SILENCE, SILENCE, None, 16000, 1, at=0.65, source=source)
    async with aclosing(floor.frames()) as items:
        for audio in (LOUD, b"\x02\x00" * 160):
            assert isinstance(await anext(items), GateWritten)
            assert isinstance(await anext(items), GateWritten)
            tail = await anext(items)
            assert isinstance(tail, GatedAudio)
            assert tail.capture == audio
            ending = await anext(items)
            assert isinstance(ending, GateWritten)
            clip_endings.append(ending)
    assert [end.gate.ended for end in clip_endings] == [("sent",), ("sent", "sent")]


async def test_audio_from_while_muted_cannot_open_a_turn_or_enter_the_next_pre_roll() -> None:
    clock = VirtualClock()
    floor = FloorControl(clock, lambda _: None)
    floor.move("listen", "conversation mode")
    clock.advance_to(1)
    floor.move("deafen", "conversation mode")
    clock.advance_to(2)
    floor.move("listen", "conversation mode")
    assert floor.captured("desk", LOUD, LOUD, None, 16000, 1, at=1.9) is None
    current = framed(floor.captured("desk", LOUD, LOUD, None, 16000, 1, at=2))
    assert current.frame.audio == current.frame.capture == LOUD
    listening = Gate(listening=frozenset({"desk"}))
    assert await frames(floor, 4) == [listening, Gate(), listening, current.frame]


async def test_the_pipeline_receives_each_gate_write_ahead_of_every_frame_captured_under_it_and_only_where_hands_is() -> (
    None
):
    floor_control = FloorControl(VirtualClock(), lambda _: None)
    desk = framed(floor_control.captured("desk", LOUD, LOUD, None, 16000, 1))
    floor_control.move("start", "push-to-talk")
    # The phone's microphone is not the pipeline's input while hands is at the desk: nothing from it is enqueued.
    assert floor_control.captured("phone", LOUD, LOUD, None, 16000, 1) is None
    talking = framed(floor_control.captured("desk", LOUD, LOUD, None, 16000, 1))
    floor_control.end(floor_control.gate.turn, "stop", "push-to-talk")
    assert await frames(floor_control, 4) == [
        desk.frame,
        Gate(Open("push-to-talk")),
        talking.frame,
        Gate(Resting("push-to-talk"), ended=("sent",)),
    ]
    # Each frame comes back with the gate it was captured under, muted as that gate mutes it: silence with the gate up,
    # intact while it is down.
    assert [(each.gate, each.frame.audio) for each in (desk, talking)] == [
        (Gate(), SILENCE),
        (Gate(Open("push-to-talk")), LOUD),
    ]


class HeldInside:
    """A lock whose first holder is held inside it until a second thread waits on it: a write made while a capture is
    inside the gate's critical section is a write that waited for it. Where nothing waits, the test releases the
    capture."""

    def __init__(self) -> None:
        self.inside, self.waited = threading.Event(), threading.Event()
        self._lock = Contended(self.waited)
        self._first = True

    def __enter__(self) -> None:
        self._lock.__enter__()
        first, self._first = self._first, False
        if first:
            self.inside.set()
            self.waited.wait()

    def __exit__(self, *_: object) -> None:
        self._lock.__exit__()


async def test_a_frame_captured_as_the_gate_is_written_is_delivered_under_the_gate_it_was_captured_under_and_ahead_of_the_write() -> (
    None
):
    """[LAW:no-ambient-temporal-coupling] the desk's capture thread frames a buffer as the loop writes the gate: the
    write waits for the frame to be enqueued, so the frame is delivered ahead of it, muted as the gate it was captured
    under mutes it. A write that does not wait is delivered first; a capture that does not take the lock never gets
    inside, and the suite's bound fails the test, saying where each thread was."""
    held = HeldInside()
    floor_control = FloorControl(VirtualClock(), lambda _: None, lock=lambda: held)
    captured: list[Framed | None] = []
    capture = threading.Thread(
        target=lambda: captured.append(floor_control.captured("desk", LOUD, LOUD, None, 16000, 1)), daemon=True
    )
    capture.start()
    try:
        held.inside.wait()
        # On the loop, as push-to-talk's edge writes it, while the capture is inside its critical section.
        floor_control.move("start", "push-to-talk")
    finally:
        # A capture no write waited on is released here, so no thread outlives the test.
        held.waited.set()
        capture.join()
    desk = framed(*captured)
    assert await frames(floor_control, 2) == [desk.frame, Gate(Open("push-to-talk"))]
    assert (desk.gate, desk.frame.audio) == (Gate(), SILENCE)


def test_a_call_connecting_during_a_desk_turn_does_not_take_the_next_question() -> None:
    call = ClientCall("phone", "first")
    _, connected = Gate().after("start", "push-to-talk").called("phone", call)
    assert connected.phone_call == call
    desk = connected.after("stop", "push-to-talk")
    assert desk.listener == "desk"
    assert desk.after("start", "phone push-to-talk").listener == call


async def test_a_desk_press_survives_arrival_and_each_call_releases_its_own_turn_once() -> None:
    floor = FloorControl(VirtualClock(), lambda _: None)
    departed: list[object] = []
    told: list[GateOpened | GateEnded] = []
    floor.on_departure(departed.append)
    floor.watch(told.append)
    first, second = ClientCall("phone", "first"), ClientCall("phone", "second")
    floor.move("start", "push-to-talk")
    floor.go("phone", first)
    ended = floor.when_gone(first)
    assert floor.gate.at_phone is None
    floor.end(floor.gate.turn, "stop", "push-to-talk")
    assert departed == []
    floor.move("start", "phone push-to-talk")
    old = floor.gate.turn
    assert departed == ["desk"]
    assert floor.gate.listener == first
    assert not ended.done()
    floor.go("desk")
    assert ended.done()
    floor.go("phone", second)
    floor.move("start", "phone push-to-talk")
    assert not floor.end(old, "stop", "phone push-to-talk")
    assert floor.gate.listener == second
    floor.go("desk")
    assert departed == ["desk", first, "desk", second]
    assert [event for event in told if isinstance(event, GateEnded)] == [
        GateEnded(TurnId(0), "stop", "push-to-talk"),
        GateEnded(TurnId(1), "stop", "call"),
        GateEnded(TurnId(2), "stop", "call"),
    ]
    floor.move("start", "push-to-talk")
    assert floor.gate.listener == "desk"
