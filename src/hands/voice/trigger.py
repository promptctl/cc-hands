"""The trigger: the way a turn of the user's is opened, at the desk or the phone, and the desk's listening
mode.

The desk's listening mode (`hands.voice.desk`, owned by `hands.voice.listening`) is the one choice: push-to-talk opens
turns in every mode, and the wake word or the voice alone in their own.
"""

from hands.core.place import Place
from hands.sessions.audit import TurnStart
from hands.voice.clips import Opener, Trigger
from hands.voice.listening import ListeningMode, WakeUnavailable
from hands.voice.listening import PhoneListeningMode as PhoneListeningMode
from hands.voice.talkkey import Side
from hands.voice.wakeword import Word


def place_of(trigger: Trigger) -> Place:
    """Where the user is when `trigger` moves the gate."""
    match trigger:
        case "push-to-talk" | "conversation mode" | "wake word" | "follow-up window":
            return "desk"
        case "phone push-to-talk" | "phone wake word":
            return "phone"


def by_hand(trigger: Trigger) -> bool:
    """Whether `trigger` is the user's hand on a key or a button, which only the user moves, rather than a voice the desk
    heard, which can be anyone's or nobody's."""
    match trigger:
        case "push-to-talk" | "phone push-to-talk":
            return True
        case "conversation mode" | "wake word" | "follow-up window" | "phone wake word":
            return False


def turn_start(opener: Opener) -> TurnStart:
    """When a turn `opener` opens cuts off what hands is saying.

    Sound the desk heard can be nobody: a cough, a door, the room. So a turn the voice opens, conversation mode's or a
    wake word's, barges in only once speech is heard in it, hands' own voice having been taken out of the sound
    (`hands.voice.echo`), so speech left in it is a person's. One the user's hand opens barges in at once,
    since pressing push-to-talk and letting go with nothing said is how the user stops hands. Words typed and sent are
    as deliberate as a press, and are words already.
    """
    match opener:
        case "typed":
            return "on the clip"
        case trigger:
            return "on the clip" if by_hand(trigger) else "on a person"


def described(
    mode: ListeningMode, word: Word, side: Side = Side.RIGHT, *, unavailable: WakeUnavailable | None = None
) -> str:
    """What hands says of a listening mode: its name, and how to talk in it, `word` being the wake word."""
    held = f"Hold {side} Shift to talk and release it to send."
    # Conversation mode has no follow-up window: speech opens every turn there (`hands.voice.desk`).
    follow_up = "After I ask you something, you can just answer for five seconds."
    match mode:
        case "off":
            if unavailable is not None:
                return f"Push-to-talk. {held} {follow_up} Triple-tap {side} Shift for conversation."
            return f"Push-to-talk. {held} {follow_up} Triple-tap {side} Command for the wake word or {side} Shift for conversation."
        case "wake word":
            return f"Say {word.phrase}, then your question. {follow_up} Triple-tap {side} Command to return to push-to-talk."
        case "conversation":
            return f"Conversation mode. Speak without a wake word. Triple-tap {side} Shift to return to push-to-talk."


# The trigger of a turn the phone's page opens by its detector hearing the wake word.
PHONE_WAKE: Trigger = "phone wake word"

# The name the brain is told the phone's page button has, spelled once for every readback that says it.
PHONE_WAKE_BUTTON = "The page's Phone wake word button"


def described_at_phone(mode: PhoneListeningMode) -> str:
    """What hands says of the phone's listening mode while hands is at the phone: its name, and that the page's own
    button sets it."""
    held = "Hold the page's button to talk, and let go to send."
    match mode:
        case "off":
            return f"The phone is not listening between turns. {held} {PHONE_WAKE_BUTTON} turns on listening for the wake word."
        case "wake word":
            return f"The phone listens for the wake word: say it, then what you want; hands answers when you finish. {held} {PHONE_WAKE_BUTTON} turns it off."
