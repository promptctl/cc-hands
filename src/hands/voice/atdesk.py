"""The desk served: its driver (`hands.voice.deskdriver`) wired to the gate, the listening mode's owner, the speaker's cues, and the
models it hears with, as the daemon runs it once the pipeline has opened its streams."""

from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextlib import AbstractAsyncContextManager, AbstractContextManager, asynccontextmanager
from typing import Protocol

from loguru import logger

from hands.clock import Clock
from hands.sessions.wide import WideEvent, annotate, begun, unit
from hands.voice import wake
from hands.voice.cues import FOLLOW_UP_WINDOW, Cue, Played, mode_cue
from hands.voice.desk import FollowUpWindowOpened, InputChanged, Made, ModeChanged, Served
from hands.voice.deskdriver import WakeWordDetector, drive, loaded
from hands.voice.floorcontrol import FloorControl, Move
from hands.voice.handsvoice import HandsVoice, RoomAudio
from hands.voice.listening import Driving
from hands.voice.pinnedfile import Unserved
from hands.voice.pushtotalk import KeyEvent
from hands.voice.turnlife import TurnDetector
from hands.voice.wakemodels import Ensured
from hands.voice.wakeword import Word


class WakeFiles(Protocol):
    def ensured(self, word: Word) -> Awaitable[Ensured]: ...


class Microphone(Protocol):
    """The desk's microphone, as the desk hears it between turns."""

    @property
    def sample_rate(self) -> int: ...

    def watching(self, changed: Callable[[bool], None], /) -> AbstractContextManager[None]: ...

    def overheard(self) -> AbstractAsyncContextManager[AsyncIterator[RoomAudio]]: ...


class Speaker(Protocol):
    """The speaker attached now: it plays a cue at once, and says each time hands starts and stops speaking."""

    def cue(self, cue: Cue) -> Played: ...

    def spoken(self) -> AbstractAsyncContextManager[AsyncIterator[HandsVoice]]: ...


def apply_move(floor_control: FloorControl, made: Made) -> tuple[Move, ...]:
    """Commit a desk move before yielding the loop to another input or a device change."""
    match made.move:
        case "stop" | "drop" | "timeout" as how:
            return floor_control.end(floor_control.gate.turn, how, made.by)
        case move:
            return floor_control.move(move, made.by, captured_at=made.captured_at)


async def serve_desk(
    *,
    floor_control: FloorControl,
    modes: Driving,
    tapped: Callable[[Clock, Callable[[KeyEvent], None]], AbstractAsyncContextManager[None]],
    microphone: Microphone,
    speaker: Callable[[], Speaker],
    over_hands: Callable[[], bool],
    built_in: Callable[[], bool],
    models: WakeFiles,
    word: Word,
    taken: Callable[[Move], Awaitable[None]],
    beat: Callable[[], None],
    record: Callable[[WideEvent], None],
    clock: Clock,
    ready: Callable[[], None] = lambda: None,
    moved: Callable[[Move], None] = lambda move: None,
) -> None:
    """Drive the desk until cancelled: each move it makes goes to the gate, and what the gate takes it as to `taken`; each
    change of listening mode plays its cue and is beaten, the driver having told `modes` of it as it stepped it. `over_hands`
    says whether hands' voice may be in what a turn opened now would keep, and `built_in` whether the desk's streams are
    on the Mac's own microphone and speakers: what the wake word is heard with (`hands.voice.wake.listening`)."""

    @asynccontextmanager
    async def inputs(into: Callable[[KeyEvent | InputChanged], None]) -> AsyncGenerator[None]:
        with microphone.watching(lambda attached: into(InputChanged(attached))):
            async with tapped(clock, into):
                yield

    def at_desk(made: Made) -> tuple[Move, ...]:
        moves = apply_move(floor_control, made)
        for move in moves:
            moved(move)
        return moves

    def cued(cue: Cue) -> None:
        logger.info(cue.line)
        speaker().cue(cue)

    async def served(act: Served) -> None:
        match act:
            case Made():
                await taken(act.move)
            case ModeChanged():
                cued(mode_cue(act))
                beat()
            case FollowUpWindowOpened(cue=play):
                if play:
                    cued(FOLLOW_UP_WINDOW)

    @asynccontextmanager
    async def hearing() -> AsyncGenerator[tuple[TurnDetector, WakeWordDetector]]:
        rate = microphone.sample_rate
        # [LAW:no-silent-failure] the models every listening mode hears with are fetched and loaded once, beside push-to-talk as
        # the desk starts: one that cannot be is the run's failure, said with what could not be loaded, never a mode
        # that fails as it is chosen.
        # [LAW:nothing-unseen] the fetch is its own unit of work, naming the files the wake word is heard with, those it
        # fetched, none once they are kept, and those it wrote over for bytes that were not the pinned ones.
        with unit("desk.fetched", record, begun(clock)):
            try:
                ensured = await models.ensured(word)
            except Unserved as error:
                raise wake.Unheard(str(error)) from error
            files = ensured.files
            annotate(**ensured.facts())
        async with (
            loaded(clock, rate, record, "desk.loaded") as turn_detector,
            wake.loaded(clock, rate, files, word, record) as heard,
        ):
            ready()
            yield turn_detector, wake.listening(clock, heard, over_hands, built_in, record)

    notify: Callable[[Served], Awaitable[None]] = served
    await drive(
        clock, inputs, microphone.overheard, hearing, lambda: speaker().spoken(), modes, notify, record, commit=at_desk
    )
