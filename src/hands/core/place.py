"""Where the user talks to hands from, and whether they can see a screen there."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Literal

# The Mac's own microphone and speakers, or the phone's page and its earbuds.
Place = Literal["desk", "phone"]


@dataclass(frozen=True)
class ClientCall:
    """One client's particular connection. A later call from the same device is a different destination."""

    device: str
    call: str


type ReplyTo = ClientCall | Literal["desk", "conversation"]


type ClientPlayback = Literal["played", "undelivered"]
type ClientSpeech = Callable[[], Awaitable[ClientPlayback]]

# The result of asking the player to say one specific line.
type LineDelivery = Literal["played", "interrupted", "undelivered"]


@dataclass
class PlaybackReceipt:
    """Completion of one sentence at its destination."""

    played: bool = False

    when_played: Callable[[], None] | None = None

    # The desktop output can prove playback from its device clock before the queued notification runs.
    desk_played: Callable[[], bool] | None = field(default=None, init=False, repr=False, compare=False)

    def played_now(self) -> bool:
        if not self.played and self.desk_played is not None and self.desk_played():
            self.confirm()
        return self.played

    def confirm(self) -> None:
        if not self.played:
            self.played = True
            self.desk_played = None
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
