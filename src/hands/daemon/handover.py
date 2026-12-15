"""What a run that restarts hands the run after it across the exec, both ways: the one author of the arguments it crosses
in and the one parse of them, with the brain's turn written to shared memory on the way out and taken from it on the
way in."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, NoReturn

from hands.brain.handover import Handed, HandedIn, Handing, Unreadable, UnreadableHandover, handed_bytes, read_handed
from hands.clock import Clock
from hands.daemon import sharedmemory
from hands.daemon.sharedmemory import Descriptor
from hands.sessions import wide
from hands.sessions.processes import Pid
from hands.sessions.wide import WideEvent, begun
from hands.voice.listening import ListeningMode

# The flags a restart's handover is passed in beside --restarted, which only hands passes.
LISTENING_MODE = "--listening-mode"
BRAIN_HANDOVER = "--brain-handover"


@dataclass(frozen=True)
class Handover[Crossing]:
    """What a run that restarts hands the next across the exec: the menu-bar indicator it showed, which the next ends for
    one of its own; the listening mode its desk was in, which the next one's starts in; and the brain's newest main turn,
    which the next one's side questions fork from until the brain sends one.

    [LAW:types-are-the-program] the brain's turn as each step of the crossing holds it: a Handing as the run hands it on,
    the descriptor of the shared memory it is `written` to as it crosses the exec in the `arguments`, and what the run
    after `taken` it to be."""

    indicator: Pid | None
    mode: ListeningMode
    brain: Crossing


def starts_at[Crossing](handover: Handover[Crossing] | None) -> ListeningMode:
    """[LAW:one-source-of-truth] the listening mode a run's desk starts in: off on a start that is no restart, and on a
    restart the mode its handover names."""
    return "off" if handover is None else handover.mode


def brain_of(handover: Handover[HandedIn] | None) -> HandedIn:
    """[LAW:one-source-of-truth] what a run was handed of the brain's turn: none on a start that is no restart."""
    return None if handover is None else handover.brain


def handed_over(
    refuse: Callable[[str], NoReturn],
    indicator: Pid | Literal["headless"] | None,
    mode: ListeningMode | None,
    brain: Descriptor | None,
) -> Handover[Descriptor | None] | None:
    """[LAW:parse-dont-validate] the one parse of `hands run`'s --restarted, --listening-mode and --brain-handover, as
    `arguments` writes them: the handover from the run before, or none on a start that is no restart, which starts with
    listening off and no turn of the brain's. Any of the others without --restarted is `refuse`d."""
    match indicator, mode:
        case None, None if brain is None:
            return None
        case None, _:
            # [LAW:single-enforcer] one refusal of every flag a restart is passed.
            flag = LISTENING_MODE if mode is not None else BRAIN_HANDOVER
            refuse(f"{flag} is a restart's, passed beside --restarted: a start that is no restart is handed nothing")
        case "headless", _:
            return Handover(None, mode or "off", brain)
        case int() as shown, None:
            # [LAW:no-mode-explosion] exception: a restart exec'd by a hands from before the listening mode was carried
            # names none, and comes back with listening off, as every restart did then; its start says
            # listening_mode_flag None. promptctl-voice-oalb.5p3 deletes this arm.
            return Handover(shown, "off", brain)
        case int() as shown, str() as named:
            return Handover(shown, named, brain)


def arguments(handover: Handover[Descriptor | None]) -> tuple[str, ...]:
    """[LAW:single-enforcer] the one author of the handover's arguments, as `handed_over` reads them back, each one
    argument."""
    return (
        "--restarted",
        "headless" if handover.indicator is None else str(handover.indicator),
        f"{LISTENING_MODE}={handover.mode}",
        *(f"{BRAIN_HANDOVER}={descriptor.number}" for descriptor in kept(handover)),
    )


def kept(handover: Handover[Descriptor | None]) -> tuple[Descriptor, ...]:
    """The descriptors the exec keeps open for the run after: those its `arguments` name."""
    return () if handover.brain is None else (handover.brain,)


def written(
    handover: Handover[Handing], clock: Clock, emit: Callable[[WideEvent], None]
) -> Handover[Descriptor | None]:
    """The handover as it crosses the exec: the brain's turn written to shared memory, named by its descriptor; none where
    there is no turn to hand on or it could not be written, and the run after starts with none, as a first start does.

    [LAW:nothing-unseen] its `brain.handover` event says what was written, the exchange its login was heard on, and its
    size, or why nothing was, and how many turns of other conversations are dropped. Written, not handed: the exec after
    it hands it on.
    """
    with wide.unit("brain.handover", emit, begun(clock)):
        brain = _written(handover.brain, clock)
    return Handover(handover.indicator, handover.mode, brain)


def _written(handing: Handing, clock: Clock) -> Descriptor | None:
    wide.annotate(dropped=handing.dropped)
    match handing.handed:
        case None:
            wide.annotate(
                exchange=None,
                credential_from=None,
                why="this run holds no main turn of the conversation the brain is in",
            )
            return None
        case Handed(session=session, turn=turn) as handed:
            data = handed_bytes(handed)
            wide.annotate(
                session=session,
                exchange=turn.exchange,
                credential_from=handed.credential_from,
                handover_bytes=len(data),
            )
            try:
                descriptor = sharedmemory.write(clock, data)
            except OSError as error:
                # [LAW:no-silent-failure] said here, the event failed: a restart is never stopped by the turn it could not
                # write, and the run after starts with none.
                wide.fail(f"the brain's newest turn could not be written to shared memory: {error}")
                return None
            wide.annotate(descriptor=descriptor.number)
            return descriptor


def taken(handover: Handover[Descriptor | None]) -> Handover[HandedIn]:
    """The handover as this run takes it: the brain's turn read from the shared memory the run before named, whose
    descriptor is closed as it is read; Unreadable, saying why, where it cannot be read."""
    return Handover(handover.indicator, handover.mode, _taken(handover.brain))


def _taken(brain: Descriptor | None) -> HandedIn:
    match brain:
        case None:
            return None
        case Descriptor():
            try:
                return read_handed(sharedmemory.read(brain))
            except (OSError, ValueError, UnreadableHandover) as error:
                # [LAW:no-silent-failure] said on the run's start (`start_facts`): a restart is never stopped by the turn it could
                # not take, and the run starts as one handed none does.
                return Unreadable(f"{type(error).__name__}: {error}")
