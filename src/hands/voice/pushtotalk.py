"""Push-to-talk at the desk: Right Shift held by itself for `LONG_PRESS_SECONDS`. A pure machine from what the keyboard did to what
the turn does.

Right Shift is also Shift, so the key cannot mean talk the moment it goes down. It means talk only once it has been held
alone that long; a quick tap is nothing, and a key pressed before then is typing: no turn starts. A turn once started
is the user's: a key, a click or a scroll while it is open leaves it open, and only its release, or the limit, ends it.
Right Shift itself is never swallowed, so Shift keeps working as Shift.
The microphone opens on the press all the same, so words said before the press means talk are kept: they reach a turn
only if push-to-talk opens one, and are thrown away if it turns out to be Shift. A turn still open `MAX_SPEECH_SECONDS`
after its press is sent as it stands: a key stuck down, or a release macOS never reported, would otherwise record the room
forever, and what the turn recorded is the user's all the same, so it reaches the brain rather than being thrown away.
"""

from dataclasses import dataclass
from typing import Literal

# The long-press threshold. 0.3 s opened turns while typing: a rest on Right Shift before a capital, which Whisper filled
# with "you" or "Okay.".
LONG_PRESS_SECONDS = 0.6
# The max-speech timeout: five minutes, because dictation runs past two (promptctl-voice-je8.rqr). A turn it ends is sent.
MAX_SPEECH_SECONDS = 300.0

Instant = float  # seconds on the monotonic clock


@dataclass(frozen=True)
class Pressed:
    """Right Shift went down."""

    at: Instant


@dataclass(frozen=True)
class Released:
    """Right Shift went up."""


@dataclass(frozen=True)
class OtherInput:
    """Anything else the hand did: another key or modifier, a click, a scroll; or Right Shift pressed in a chord."""


@dataclass(frozen=True)
class LongPressed:
    """The long press: `LONG_PRESS_SECONDS` have passed since the press made at `pressed_at`, whatever happened in between."""

    pressed_at: Instant


@dataclass(frozen=True)
class TimedOut:
    """The time-out timer that guards a stuck push-to-talk, as on a two-way radio: `MAX_SPEECH_SECONDS` have passed since
    the press made at `pressed_at`, whatever happened in between."""

    pressed_at: Instant


@dataclass(frozen=True)
class CommandPressed:
    """Right Command went down by itself: to push-to-talk, a modifier like any other; counted, a tap (`hands.voice.taps`)."""

    at: Instant


@dataclass(frozen=True)
class CommandReleased:
    """Right Command went up: nothing to push-to-talk, which its press has already made Shift, and no break in a tap's count."""


KeyEvent = Pressed | Released | OtherInput | LongPressed | TimedOut | CommandPressed | CommandReleased


@dataclass(frozen=True)
class Idle:
    pass


@dataclass(frozen=True)
class Arming:
    """Right Shift is down alone, pressed at `since`, and not yet held long enough to mean talk."""

    since: Instant


@dataclass(frozen=True)
class Talking:
    """A turn is open, from the press made at `since`."""

    since: Instant


@dataclass(frozen=True)
class Typing:
    """Right Shift is down as Shift: its release ends nothing."""


PushToTalk = Idle | Arming | Talking | Typing

# What an edge of push-to-talk does: opens the microphone on a press, closes it on a press that was Shift after all, and
# to the turn: opens it, closes it and sends it, or closes it and sends it for being open too long. It throws no turn away.
PushToTalkMove = Literal["arm", "disarm", "start", "stop", "timeout"]
# The moves of the gate that begin something: a press, an open clip, or a place's listening, and take them back.
Beginning = Literal["arm", "disarm", "start", "listen", "deafen"]
# The moves that end a clip: sent as it stands, thrown away, or sent for being open too long.
Ending = Literal["stop", "drop", "timeout"]
# Every move of the gate: push-to-talk's, the wake word's throwing away of a wake that asked nothing, and the desk's
# (`hands.voice.desk`) having the microphone listen between turns, and stop.
Move = Beginning | Ending


def asked(event: KeyEvent) -> tuple[tuple[Instant, LongPressed | TimedOut], ...]:
    """What `event` asks to be told later, and at what instant: a press, once it has been held `LONG_PRESS_SECONDS` and once
    `MAX_SPEECH_SECONDS`, counted from the press itself."""
    match event:
        case Pressed(at=at):
            return (at + LONG_PRESS_SECONDS, LongPressed(at)), (at + MAX_SPEECH_SECONDS, TimedOut(at))
        case _:
            return ()


def step(push_to_talk: PushToTalk, event: KeyEvent) -> tuple[PushToTalk, tuple[PushToTalkMove, ...]]:
    """Push-to-talk after `event`, and what it does: most keystrokes do nothing."""
    match push_to_talk, event:
        # A press is a fresh start whatever came before: one that finds the key already down proves a release went by
        # unseen, and a turn still open is sent, as that release would have sent it.
        case Talking(), Pressed(at=at):
            return Arming(at), ("stop", "arm")
        case _, Pressed(at=at):
            return Arming(at), ("arm",)
        # [LAW:no-ambient-temporal-coupling] a LongPressed counts only for the press it was scheduled for: one left over
        # from an earlier press, released and pressed again since, names another instant and changes nothing.
        case Arming(since=since), LongPressed(pressed_at=pressed_at) if pressed_at == since:
            return Talking(since), ("start",)
        # The key may still be down: its release, when it comes, ends nothing.
        case Talking(since=since), TimedOut(pressed_at=pressed_at) if pressed_at == since:
            return Typing(), ("timeout",)
        case Arming(), OtherInput():
            return Typing(), ("disarm",)
        case Talking(), Released():
            return Idle(), ("stop",)
        case Arming(), Released():
            return Idle(), ("disarm",)
        case Typing(), Released():
            return Idle(), ()
        case _:
            return push_to_talk, ()
