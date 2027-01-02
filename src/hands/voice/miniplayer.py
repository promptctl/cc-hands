"""The Mini Player as seen at the desk, on the voice service's event loop."""

from collections import deque
from collections.abc import Callable
from typing import TYPE_CHECKING, Literal, TypedDict

if TYPE_CHECKING:
    from hands.clock import Clock
    from hands.voice.clips import Synthesis


IDLE_SECONDS = 8.0
Size = Literal["dot", "small", "medium", "large"]
Panel = Literal["conversation", "notices", "sessions"]
Choice = Literal["show", "hide", "stay", "auto", Size, Panel, "collapse"]
Activity = Literal["Ready", "Listening", "Thinking", "Speaking"]


class Message(TypedDict):
    who: Literal["You", "Hands", "Notice"]
    text: str


class View(TypedDict):
    visible: bool
    fade: bool
    pinned: bool
    size: Size
    panel: Panel | None
    activity: Activity
    messages: list[Message]


class MiniPlayer:
    def __init__(self, clock: "Clock") -> None:
        self._clock = clock
        self._busy: Callable[[], bool] = lambda: False
        self._turn: Callable[[], str | None] = lambda: None
        self._size: Size = "small"
        self.panel: Panel | None = None
        self.selection_error: str | None = None
        self._pinned = False
        self._until: float | Literal["hide", "fade"] = "hide"
        self._messages: deque[Message] = deque(maxlen=32)
        self._open: int | None = None
        self._heard: set[int] = set()
        self._last_clip = 0
        self._rendering: str | None = None
        self._speaking: Synthesis | None = None
        self._hidden_through = 0
        self._hidden_turn: str | None = None

    def bind(self, busy: Callable[[], bool], turn: Callable[[], str | None]) -> None:
        self._busy = busy
        self._turn = turn

    def choose(self, choice: Choice) -> None:
        match choice:
            case "conversation" | "notices" | "sessions":
                self.panel = choice
                self.selection_error = None
                self._show()
            case "collapse":
                self.panel = None
                self._extend()
            case "hide":
                self.panel = None
                self._pinned = False
                self._until = "hide"
                # [LAW:no-ambient-temporal-coupling] Hide can arrive while capturing the request,
                # inside the tool call itself, or after the brain has finished and audio is playing.
                self._hidden_through = self._last_clip
                self._hidden_turn = (
                    self._turn() or self._rendering or (self._speaking.turn_id if self._speaking else None)
                )
            case "stay":
                self._pinned = True
                self._show()
            case "auto":
                self._pinned = False
                self._extend()
            case "show":
                self._show()
            case size:
                self.panel = None
                self._size = size
                self._extend()

    def opened(self, number: int) -> None:
        self._last_clip = self._open = number

    def heard(self, number: int, text: str | None = None) -> None:
        # [LAW:single-enforcer] Speech recognized at onset and the eventual transcript
        # are one reason to appear, even if the user hides us between the two.
        if number not in self._heard:
            self._heard.add(number)
            if number > self._hidden_through:
                self._show()
        if text:
            self._messages.append(Message(who="You", text=text))

    def released(self, number: int) -> None:
        if number == self._open:
            self._open = None

    def resolved(self, number: int) -> None:
        if number in self._heard:
            self._heard.remove(number)
            self._extend()

    def rendering(self, turn_id: str | None) -> None:
        if self._rendering is not None:
            self._extend()
        self._rendering = turn_id

    def sentence(self, synthesis: "Synthesis") -> None:
        """At local routing, even when muted. This grants no playback receipt."""
        self._speaking = synthesis
        if (synthesis.clip is None or synthesis.clip.number > self._hidden_through) and (
            synthesis.turn_id is None or synthesis.turn_id != self._hidden_turn
        ):
            self._show()
        who = "Notice" if synthesis.reply_to is None else "Hands"
        self._messages.append(Message(who=who, text=synthesis.line.text.strip()))

    def quiet(self) -> None:
        self._speaking = None
        self._extend()

    def notice(self, text: str) -> None:
        self._messages.append(Message(who="Notice", text=text))

    def _show(self) -> None:
        self._until = self._clock.now() + IDLE_SECONDS

    def _extend(self) -> None:
        if isinstance(self._until, float):
            self._show()

    def _activity(self) -> Activity:
        if self._open in self._heard:
            return "Listening"
        if self._speaking is not None:
            return "Speaking"
        if self._heard or self._rendering is not None or self._busy():
            return "Thinking"
        return "Ready"

    def view(self) -> View:
        activity = self._activity()
        # Reading a panel holds Auto only until collapse. Stay Visible remains an independent choice.
        if activity != "Ready" or self.panel is not None:
            self._extend()
        elif isinstance(self._until, float) and not self._pinned and self._clock.now() >= self._until:
            self._until = "fade"
        return View(
            visible=isinstance(self._until, float),
            fade=self._until == "fade",
            pinned=self._pinned,
            size=self._size,
            panel=self.panel,
            activity=activity,
            messages=list(self._messages),
        )
