"""The trigger: the way a turn of the user's is opened, at the desk or the phone, and the desk's listening
mode.

The desk's listening mode (`hands.voice.desk`, owned by `hands.voice.listening`) is the one choice: push-to-talk opens
turns in every mode, and the wake word or the voice alone in their own.
"""

from typing import Literal

from hands.core.place import Place
from hands.sessions.audit import TurnStart
from hands.voice.clips import Opener, Trigger
from hands.voice.listening import ListeningMode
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


def described(mode: ListeningMode, word: Word) -> str:
    """What hands says of a listening mode: its name, and how to talk in it, `word` being the wake word."""
    held = "Hold right Shift to talk and release it to send."
    follow_up = "You can follow up for five seconds after each reply."
    match mode:
        case "off":
            return f"Push-to-talk. {held} {follow_up} Triple-tap right Command for the wake word or right Shift for conversation."
        case "wake word":
            return f"Say {word.phrase}, then your question. {follow_up} Triple-tap right Command to return to push-to-talk."
        case "conversation":
            return f"Conversation mode. Speak without a wake word. Triple-tap right Shift to return to push-to-talk. {follow_up}"


# The trigger of a turn the phone's page opens by its detector hearing the wake word.
PHONE_WAKE: Trigger = "phone wake word"

# The listening modes the phone has between turns, which its page tells: it is deaf in "off" alone, and hears for its wake
# word otherwise.
PhoneListeningMode = Literal["off", "wake word"]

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
