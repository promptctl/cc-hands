"""The listening modes the desk has between the user's turns, and their one owner, named apart from the desk
(`hands.voice.desk`) so the CLI, which holds the owner across the run and carries its mode across a restart, names them
with nothing of the desk's audio loaded."""

import asyncio
from dataclasses import dataclass
from typing import Literal, Protocol, get_args

from hands.sessions.payload import one_of

# The listening modes that listen between turns; under "off" the desk is deaf but for the follow-up window after hands
# speaks (`hands.voice.desk`).
Listens = Literal["wake word", "conversation"]
# One flat Literal, so a tool argument of it has a schema: "off" and every mode of Listens.
ListeningMode = Literal["off", "wake word", "conversation"]
LISTENING_MODES: tuple[ListeningMode, ...] = get_args(ListeningMode)
PhoneListeningMode = Literal["off", "wake word"]
PHONE_MODES: tuple[PhoneListeningMode, ...] = get_args(PhoneListeningMode)

# Who asks the desk for a listening mode by naming it: the brain's tool, asked by voice, or a page's mode button, the phone's or
# the gallery's.
Asker = Literal["tool", "page"]


def parse_listening_mode(text: str) -> ListeningMode:
    """The listening mode `text` names; raises Rejected naming the modes where it names none."""
    return one_of(text, LISTENING_MODES, "hands listens in")


@dataclass(frozen=True)
class Choice:
    """A listening mode `by` asked for, and the mode the desk was in as the choice was stepped, answered once it is."""

    mode: ListeningMode
    by: Asker
    was: asyncio.Future[ListeningMode]


class Listening(Protocol):
    """The listening mode as the tools and the pages see it: its mode now, and a choice of another."""

    @property
    def mode(self) -> ListeningMode: ...

    async def choose(self, mode: ListeningMode, by: Asker) -> ListeningMode: ...


class Listened(Protocol):
    """The listening mode as the run's end reads it: the mode it listened in, the one last chosen, which a
    restart starts in, and how many choices asked for were never taken."""

    @property
    def mode(self) -> ListeningMode: ...

    @property
    def last_chosen(self) -> ListeningMode: ...

    @property
    def unanswered(self) -> int: ...


class Stepped(Protocol):
    """The desk as its driver stepped it (`hands.voice.desk.Desk`): the listening mode it is in, and the mode last chosen,
    which it takes once its models are loaded."""

    @property
    def mode(self) -> ListeningMode: ...

    @property
    def chosen(self) -> ListeningMode: ...


class Driving(Protocol):
    """The listening mode as the desk's driver holds it, the one that steps it: the mode the run starts in,
    the next choice asked for, its answer, and the desk as each step left it."""

    @property
    def last_chosen(self) -> ListeningMode: ...

    @property
    def mode(self) -> ListeningMode: ...

    async def taken(self) -> Choice: ...

    def answer(self, choice: Choice) -> None: ...

    def stepped(self, desk: Stepped) -> None: ...


class ListeningModes:
    """The one owner of the desk's listening mode. The run's start makes it in the mode the run starts in, off or the
    one a restart carried, and its end reads it as Listened; the desk's driver alone holds it as Driving, making its desk
    in that mode, taking and answering each choice in order with the taps, and telling it the desk after every step;
    the tools and the pages hold it as Listening, which reads and asks.

    [LAW:no-shared-mutable-globals] each holder is handed the port it uses, so only the driver can write the mode, and
    a choice is asked only through `choose`. All of them run on the event loop.
    """

    def __init__(self, start: ListeningMode) -> None:
        # Off, as the desk listens before its models are loaded, holding the start's choice.
        self._mode: ListeningMode = "off"
        self._chosen: ListeningMode = start
        self._asked_for: asyncio.Queue[Choice] = asyncio.Queue()
        self._asked = 0
        self._answered = 0

    async def choose(self, mode: ListeningMode, by: Asker) -> ListeningMode:
        """Ask the desk for `mode`, and get back the mode it was in as the driver took the choice."""
        was: asyncio.Future[ListeningMode] = asyncio.get_running_loop().create_future()
        self._asked += 1
        self._asked_for.put_nowait(Choice(mode, by, was))
        return await was

    async def taken(self) -> Choice:
        """The next choice asked for, in the order they were asked."""
        return await self._asked_for.get()

    def answer(self, choice: Choice) -> None:
        """The driver's answer to `choice`, as it takes it to step: the listening mode it found."""
        self._answered += 1
        # A tool call cancelled while it waited, the user cutting the brain off, is answered by no one; its choice is the
        # user's all the same.
        if not choice.was.cancelled():
            choice.was.set_result(self._mode)

    def stepped(self, desk: Stepped) -> None:
        """The driver's report of the desk as it stepped it."""
        self._mode, self._chosen = desk.mode, desk.chosen

    @property
    def mode(self) -> ListeningMode:
        """The listening mode now."""
        return self._mode

    @property
    def last_chosen(self) -> ListeningMode:
        """The listening mode last chosen, which a restart starts in: the one the desk is in, or will be once its models load."""
        return self._chosen

    @property
    def unanswered(self) -> int:
        """How many choices were asked for that the driver is yet to take: each, at the run's end, a choice never made."""
        return self._asked - self._answered
