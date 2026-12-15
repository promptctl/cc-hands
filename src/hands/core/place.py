"""Where the user talks to hands from, and whether they can see a screen there."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

# The Mac's own microphone and speakers, or the phone's page and its earbuds.
Place = Literal["desk", "phone"]


@dataclass(frozen=True)
class ClientCall:
    """One client's particular connection. A later call from the same device is a different destination."""

    device: str
    call: str


type ReplyTo = ClientCall | Literal["desk", "conversation"]


type ClientPlayback = Literal["hub", "played", "undelivered"]


@dataclass
class PlaybackReceipt:
    """Completion of one sentence at its destination."""

    played: bool = False

    when_played: Callable[[], None] | None = None

    def confirm(self) -> None:
        if not self.played:
            self.played = True
            if self.when_played is not None:
                self.when_played()


class ReadbackReceipt(PlaybackReceipt):
    """The readback whose audible completion makes a spoken choice or proposed action available."""


class SelectionReceipt(ReadbackReceipt):
    """Hearing the rest of a list on replay can complete the listener's set of choices."""


# Whether the user can see a screen: a hint the brain chooses by, never a limit on what hands does.
Modality = Literal["screen", "audio-only"]


def modality_at(place: Place) -> Modality:
    """The modality a place starts in: the way the user talks to hands sets it, and they can switch it by voice."""
    match place:
        case "desk":
            return "screen"
        case "phone":
            return "audio-only"


def told(modality: Modality) -> str:
    """The note the brain reads beside the user's words."""
    match modality:
        case "screen":
            return "[hands] The user can see a screen."
        case "audio-only":
            return "[hands] The user is audio-only: they cannot see a screen."
