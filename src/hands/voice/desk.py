"""The desk: how a turn of the user's is opened at the Mac, by push-to-talk in every mode, by the voice in two, and in
the follow-up window after hands asks the user something.

The desk is in one of three listening modes (`hands.voice.listening`). Off, it is deaf to the room between turns; it is at off
until the models it hears with are loaded, and then in the mode last chosen, first by the run's start: off on a cold
start and, on a restart, the mode the run before it was in. Under the wake word, saying it opens a turn. In conversation mode, speech
alone opens each turn. In every mode Right Shift held alone opens a turn and its release sends it
(`hands.voice.pushtotalk`). A triple tap of Right Command toggles the wake word, and one of Right Shift toggles conversation
mode (`hands.voice.taps`); either switches straight from the other, and the brain's tools and the pages' mode
buttons choose a mode as a tap does.

Off and under the wake word, hands' words that ask the user something (`hands.voice.handsvoice.asks`) open a follow-up
window once they have played at the desk. Until `FOLLOW_UP_WINDOW_SECONDS` have passed, speech alone opens a turn, so the
user can answer with no push-to-talk and no wake word. Conversation mode has none, since speech there opens every turn, so
choosing it closes the window and drops speech begun in it. Hands speaking again closes it too, and so does its time;
speech that started in it goes on past either, to the turn it opens or to nothing. A turn the voice opened is closed by
end-of-turn detection, by the rules of any voice turn's end (`hands.voice.voiceturn`).

[LAW:types-are-the-program] the desk is one value whose variants carry the mode, in a field, in what let the voice open
what it has open, or, for Woke, which exists under the wake word alone, in the variant itself, so whether it hears the
room (`hears`), which trigger has the turn, and whether push-to-talk is down are each said once: a push-to-talk turn and a
voice turn are never open together, and the gate is told the desk hears exactly while it does (`step`).
"""

from dataclasses import dataclass, field, replace
from typing import Literal

from hands.voice import voiceturn
from hands.voice.clips import Trigger
from hands.voice.floorcontrol import Move
from hands.voice.handsvoice import DeskQuiet, HandsStartedSpeaking, HandsStoppedSpeaking, Spoken
from hands.voice.listening import Asker, ListeningMode, Listens, WakeUnavailable
from hands.voice.pushtotalk import Arming, Idle, Instant, KeyEvent, Pressed, PushToTalk, Talking, TapInterrupted, Typing
from hands.voice.pushtotalk import (
    step as push_to_talk_step,
)
from hands.voice.taps import TapKey, Taps, counted
from hands.voice.voiceturn import (
    Ended,
    Going,
    Judging,
    MaxSpeechTimeout,
    NoInputTimeout,
    Speaking,
    SpeechStarted,
    SpeechStarting,
    SpeechStopped,
    Told,
    Turn,
    TurnEnded,
    TurnId,
    Waiting,
)

# Who chose a mode: the start, the mode the run starts in; a triple tap, toggling it; or whoever asked for it by name.
Chooser = Literal["start", "tap"] | Asker

# How long after hands stops speaking the user may start a follow-up with no push-to-talk and no wake word.
FOLLOW_UP_WINDOW_SECONDS = 5.0


@dataclass(frozen=True)
class Woken:
    """When the detector heard the wake word on the desk's microphone."""

    at: Instant


@dataclass(frozen=True)
class Chosen:
    """`by` chose `mode`."""

    mode: ListeningMode
    by: Asker


@dataclass(frozen=True)
class ModelsLoaded:
    """The shared turn models are loaded. Wake may still be unavailable."""

    wake_unavailable: WakeUnavailable | None = None


@dataclass(frozen=True)
class InputChanged:
    """The desk input became unavailable or ready again through mute or a stream change."""

    attached: bool


@dataclass(frozen=True)
class FollowUpWindowOver:
    """The follow-up window open until `until` is due to close."""

    until: Instant


# Hands' words at the desk played out, its sender with more to say or done: what `answerable` decides the window by.
PlayedOut = DeskQuiet | HandsStoppedSpeaking
# What the desk hears beside hands' words playing out.
Heard = Woken | Told | HandsStartedSpeaking | FollowUpWindowOver
# What the desk hears and is told beside push-to-talk and the modes: the user's speech and the wake word, the deadlines a turn
# the voice opened set itself, hands' own voice, and the follow-up window's end.
VoiceEvent = Heard | PlayedOut
Event = KeyEvent | VoiceEvent | Chosen | ModelsLoaded | InputChanged


@dataclass(frozen=True)
class Resting:
    """No turn open and push-to-talk up: deaf under "off", listening under the other two."""

    mode: ListeningMode
    # Hands' last sample out, a window due to open after its words, and its sender still deciding whether another sentence
    # follows: the desk hears the room as that window would, so an answer begun now is kept for it.
    quiet: bool = False

    @property
    def push_to_talk(self) -> "PushToTalkUnderVoice":
        """Right Shift, up."""
        return Idle()


# Right Shift under what the voice has open: up, down and not yet held long enough to mean talk, or down as Shift.
PushToTalkUnderVoice = Idle | Arming | Typing


@dataclass(frozen=True)
class FollowUpWindow:
    """Speech can open a turn until this deadline, even across a change between off and the wake word."""

    mode: ListeningMode
    until: Instant


@dataclass(frozen=True)
class FollowUp:
    """The user's follow-up to hands, in `mode`, begun in the follow-up window: it goes on once the window has closed."""

    mode: ListeningMode


# What lets the voice open a turn: the mode's own listening, the follow-up window while it is open, and the follow-up begun in it.
VoiceOpener = Listens | FollowUpWindow | FollowUp


@dataclass(frozen=True)
class InWindow:
    """The follow-up window, `window`, open with nothing yet said in it."""

    window: FollowUpWindow
    push_to_talk: PushToTalkUnderVoice = field(default_factory=Idle)


@dataclass(frozen=True)
class Starting:
    """What may be speech has started where speech alone opens a turn, `by` conversation mode, the follow-up window, or a
    follow-up begun in it: the microphone is armed and the turn is not open."""

    by: Literal["conversation"] | FollowUpWindow | FollowUp
    push_to_talk: PushToTalkUnderVoice = field(default_factory=Idle)


@dataclass(frozen=True)
class Woke:
    """The wake word opened a turn, which waits for what is asked to start (`hands.voice.voiceturn`)."""

    turn: Waiting
    push_to_talk: PushToTalkUnderVoice = field(default_factory=Idle)

    @property
    def by(self) -> Literal["wake word"]:
        return "wake word"


@dataclass(frozen=True)
class ByVoice:
    """A turn the voice opened, with speech in it, `by` the mode's own listening, said after the wake word or opened by
    speech in conversation mode, or by the user's follow-up to hands."""

    by: Listens | FollowUp
    turn: Speaking
    push_to_talk: PushToTalkUnderVoice = field(default_factory=Idle)


PushToTalkDown = Arming | Talking | Typing


@dataclass(frozen=True)
class ByHand:
    """Right Shift is down, in `mode`: arming, a push-to-talk turn open, or Shift typing."""

    mode: ListeningMode
    push_to_talk: PushToTalkDown


@dataclass(frozen=True)
class HeldAnswer:
    """Shift now ends the voice clip that was recording when the hold was recognized."""

    mode: ListeningMode
    push_to_talk: Talking
    opener: Trigger


Phase = Resting | InWindow | Starting | Woke | ByVoice | ByHand | HeldAnswer


@dataclass(frozen=True)
class Loading:
    """The models every mode hears with are loading, so the desk is at off whatever is chosen, and only push-to-talk is
    read: `chosen` is the mode it is in once they are loaded, chosen `by`, and `push_to_talk` where Right Shift is."""

    chosen: ListeningMode
    by: Chooser
    push_to_talk: PushToTalk = field(default_factory=Idle)


@dataclass(frozen=True)
class Loaded:
    """The models are loaded: the desk is where its phase is."""

    phase: Phase


@dataclass(frozen=True)
class Desk:
    """Whether the models the desk hears with are loaded, and where it is; the presses a triple tap has counted so far;
    and how many turns the voice has opened, which names the next.

    [LAW:types-are-the-program] a desk whose models load holds no phase of its own but push-to-talk's, at off, so it cannot
    hear the room before anything can; and it is made from the mode its run starts in.
    """

    models: Loading | Loaded
    taps: Taps = field(default_factory=Taps)
    turns: TurnId = field(default_factory=lambda: TurnId(0))
    attached: bool = True
    wake_unavailable: WakeUnavailable | None = None

    def unavailable_for(self, mode: ListeningMode) -> WakeUnavailable | None:
        return self.wake_unavailable if mode == "wake word" else None

    @property
    def listening(self) -> VoiceOpener | None:
        return listening(self.phase) if self.attached else None

    @classmethod
    def starting(cls, mode: ListeningMode) -> "Desk":
        """A run's desk, its models still to load, to be in `mode` once they are: the start's choice."""
        return cls(Loading(mode, "start"))

    @property
    def phase(self) -> Phase:
        match self.models:
            case Loading(push_to_talk=push_to_talk):
                match push_to_talk:
                    case Idle():
                        return Resting("off")
                    case Arming() | Talking() | Typing():
                        return ByHand("off", push_to_talk)
            case Loaded(phase=phase):
                return phase

    @property
    def window(self) -> FollowUpWindow | None:
        return _window(self.phase)

    @property
    def mode(self) -> ListeningMode:
        """The mode the desk is in, which it hears the room in between turns."""
        return mode_of(self.phase)

    @property
    def chosen(self) -> ListeningMode:
        """The mode last chosen: the one the desk is in, or will be once its models are loaded."""
        match self.models:
            case Loading(chosen=chosen):
                return chosen
            case Loaded():
                return self.mode


def mode_of(phase: Phase) -> ListeningMode:
    match phase:
        case Resting(mode=mode) | ByHand(mode=mode) | HeldAnswer(mode=mode) | InWindow(window=FollowUpWindow(mode=mode)):
            return mode
        case Starting(by=by) | Woke(by=by) | ByVoice(by=by):
            return _mode(by)


def _mode(by: VoiceOpener) -> ListeningMode:
    """The mode what the voice has open `by` was opened in, and returns to."""
    match by:
        case FollowUpWindow(mode=mode) | FollowUp(mode=mode):
            return mode
        case "wake word" | "conversation" as mode:
            return mode


def _trigger(by: VoiceOpener) -> Trigger:
    """The trigger what the voice has open `by` is opened by."""
    match by:
        case FollowUpWindow() | FollowUp():
            return "follow-up window"
        case "wake word":
            return "wake word"
        case "conversation":
            return "conversation mode"


def listening(phase: Phase) -> VoiceOpener | None:
    """What the desk hears the room for at `phase`, which the gate was told it listens by: its listening mode, where that listens,
    whatever is open in it; off, the follow-up window or the follow-up begun in it; None where it is deaf."""
    match mode_of(phase), phase:
        case "wake word" | "conversation" as mode, _:
            return mode
        case "off", HeldAnswer() | Resting(quiet=True):
            return FollowUp("off")
        case "off", InWindow(window=window):
            return window
        case "off", Starting(by=FollowUpWindow() | FollowUp() as by) | ByVoice(by=FollowUp() as by):
            return by
        case "off", _:
            return None


def hears(phase: Phase) -> bool:
    """Whether the desk hears the room at `phase`."""
    return listening(phase) is not None


@dataclass(frozen=True)
class Made:
    """A move of the gate, and the trigger that made it."""

    move: Move
    by: Trigger
    captured_at: Instant | None = None


@dataclass(frozen=True)
class ModeChanged:
    """The mode changed, from `was` to `now`, chosen `by`."""

    was: ListeningMode
    now: ListeningMode
    by: Chooser


@dataclass(frozen=True)
class WakeRefused:
    """A physical shortcut requested wake while the model is unavailable."""

    unavailable: WakeUnavailable


@dataclass(frozen=True)
class FollowUpWindowOpened:
    """The follow-up window opened for an answer to what hands' words `asked`: its cue plays, and `end` is to be told as
    it is due."""

    end: FollowUpWindowOver
    asked: tuple[str, ...]


# What closed the follow-up window: speech in it opening a turn, the wake word said in it, its time, hands speaking again,
# push-to-talk, or a change of mode.
Closer = Literal["answered", "wake word", "time", "hands", "push-to-talk", "mode", "input lost"]


@dataclass(frozen=True)
class FollowUpWindowClosed:
    """The follow-up window closed, `by` what closed it: each window opened closes once."""

    by: Closer


# Why no follow-up window opened when hands stopped speaking: it spoke at the phone, at a desk with no microphone, or
# nowhere; the models the window is heard with are still loading; the desk is in conversation mode, where speech opens
# every turn; hands' last words asked the user nothing; or something is open already, a turn, push-to-talk, or a
# follow-up begun.
Unopened = Literal["phone", "deaf desk", "undelivered", "loading", "conversation", "not asked", "busy"]


@dataclass(frozen=True)
class NoFollowUpWindow:
    """Hands stopped speaking, its words having `asked` what they did, and no follow-up window opened, for `why`."""

    why: Unopened
    asked: tuple[str, ...]


# What the desk does that the one serving it carries out: the gate's moves, a change of mode, and the follow-up window's cue.
Served = Made | ModeChanged | FollowUpWindowOpened
# What the desk does: what its server carries out, asking Smart Turn whether the speech that just stopped ends the turn,
# and what became of each time hands stopped speaking.
Act = Served | Judging | FollowUpWindowClosed | NoFollowUpWindow | WakeRefused


def step(desk: Desk, event: Event) -> tuple[Desk, tuple[Act, ...]]:
    """The desk after `event`, and what it does."""
    stepped, acts = _stepped(desk, event)
    # A lost hold retires the pre-roll even in a mode that normally keeps the last second between presses.
    lost_hold = isinstance(event, TapInterrupted) and bool(acts)
    gated = _gated(desk.listening, stepped.listening, acts, lost_hold)
    return stepped, (*gated, *_closed(desk.phase, stepped.phase, event))


def _gated(
    heard: VoiceOpener | None, hearing: VoiceOpener | None, acts: tuple[Act, ...], lost_hold: bool
) -> tuple[Act, ...]:
    """`acts`, with the gate told the desk hears the room as it starts to, ahead of anything it arms, and that it no longer
    does as it stops, after whatever ended what it heard for.

    [LAW:single-enforcer] the one rule that keeps the gate hearing the desk's room exactly while the desk does, however its
    phase moved: a mode chosen, the follow-up window opening or closing, push-to-talk, or a turn's end."""
    if lost_hold and heard is not None and hearing is not None:
        return (*acts, Made("deafen", _trigger(heard)), Made("listen", _trigger(hearing)))
    if heard is None and hearing is not None:
        return (Made("listen", _trigger(hearing)), *acts)
    if heard is not None and hearing is None:
        return (*acts, Made("deafen", _trigger(heard)))
    return acts


# How the models are reset, where what the desk listens to the room for has changed: `full`, with nothing of the room
# before it, where the desk has just begun to listen to the room or its listening mode changed; `speech_state`, only the speech
# detector's state, so speech already in progress starts for the desk, where it heeds speech it was ignoring in a mode
# that listens, as push-to-talk comes up or the follow-up window opens.
ModelReset = Literal["full", "speech_state"]


def model_reset(was: Phase, now: Phase) -> ModelReset | None:
    """How the models are reset before the next buffer, once the desk has moved from `was` to `now`, if at all.

    [LAW:one-source-of-truth] the desk's own say of when what it hears the room for changed, as `voiceturn.asked` is a
    turn's of what it is to be told later."""
    if not hears(now):
        return None
    if not hears(was) or changes_source(was, now):
        return "full"
    if (isinstance(was, ByHand) and not isinstance(now, ByHand)) or (_window(was) is None and _window(now) is not None):
        return "speech_state"
    return None


def _window(phase: Phase) -> FollowUpWindow | None:
    """The follow-up window open at `phase`, if one is: nothing said in it yet, or what may be speech started."""
    match phase:
        case InWindow(window=window) | Starting(by=FollowUpWindow() as window):
            return window
        case _:
            return None


def _same_window(was: Phase, now: Phase) -> bool:
    previous, current = _window(was), _window(now)
    return previous is not None and current is not None and previous.until == current.until


def changes_source(was: Phase, now: Phase) -> bool:
    """[LAW:one-source-of-truth] Changing modes inside a follow-up keeps hearing the same answer.
    Its recording, in-flight speech detection and first sample have the same lifetime."""
    return mode_of(was) != mode_of(now) and not _same_window(was, now)


def _closed(was: Phase, now: Phase, event: Event) -> tuple[FollowUpWindowClosed, ...]:
    """What closed the follow-up window open at `was`, if `event`, moving the desk to `now`, closed it.

    [LAW:nothing-unseen] the one place a window's close is said, however the step closed it, so each window opened is
    accounted for once, by what closed it."""
    if _window(was) is None or _same_window(was, now):
        return ()
    if mode_of(now) != mode_of(was):
        return (FollowUpWindowClosed("mode"),)
    match event:
        case InputChanged():
            return (FollowUpWindowClosed("input lost"),)
        case SpeechStarted():
            return (FollowUpWindowClosed("answered"),)
        case Woken():
            return (FollowUpWindowClosed("wake word"),)
        case FollowUpWindowOver():
            return (FollowUpWindowClosed("time"),)
        case HandsStartedSpeaking():
            return (FollowUpWindowClosed("hands"),)
        case _ if isinstance(event, KeyEvent):
            return (FollowUpWindowClosed("push-to-talk"),)
        case _:
            # [LAW:no-silent-failure] an event that closes a window by no cause the desk names was stepped wrongly.
            raise RuntimeError(f"the follow-up window closed on {event}, which closes none")


def _stepped(desk: Desk, event: Event) -> tuple[Desk, tuple[Act, ...]]:
    if isinstance(event, InputChanged):
        if event.attached:
            return replace(desk, attached=True), ()
        # [LAW:no-ambient-temporal-coupling] retire the old recording before deafen can vacate it as sent.
        match desk.models:
            case Loading() as loading:
                reset: Loading | Loaded = replace(loading, push_to_talk=Idle())
            case Loaded():
                reset = Loaded(Resting(desk.mode))
        return replace(desk, models=reset, attached=False, taps=Taps()), _abandon(desk.phase)
    # [LAW:single-enforcer] hands' words played out are `answerable`'s alone to decide, a detached or loading desk
    # included, so they reach it ahead of the guards below.
    if isinstance(event, PlayedOut):
        return _played_out(desk, event)
    if not desk.attached and isinstance(event, KeyEvent | VoiceEvent):
        return desk, ()
    if isinstance(event, VoiceEvent):
        return _told(desk, event)
    match event, desk.models:
        case Chosen(mode=mode, by=by), _:
            return _chosen(desk, mode, by)
        case ModelsLoaded(wake_unavailable=unavailable), Loading(chosen=chosen, by=by):
            # [LAW:no-ambient-temporal-coupling] the mode chosen while they loaded is the desk's from now, its change
            # said, as any choice's is once they are loaded.
            loaded = replace(desk, models=Loaded(desk.phase), wake_unavailable=unavailable)
            return _chosen(loaded, chosen, by)
        case ModelsLoaded(), Loaded():
            # [LAW:no-silent-failure] the models load once a run: told so twice, the desk was stepped wrongly.
            raise RuntimeError("the desk was told its models were loaded once they already were")
        case _, models:
            taps, tapped = counted(desk.taps, event)
            match models:
                case Loading(push_to_talk=push_to_talk):
                    down, moves = push_to_talk_step(push_to_talk, event)
                    stepped, acts = (
                        replace(models, push_to_talk=down),
                        tuple[Act, ...](Made(move, "push-to-talk") for move in moves),
                    )
                case Loaded(phase=was):
                    phase, acts = _key_event(was, event)
                    stepped = Loaded(phase)
            # [LAW:one-source-of-truth] a press held to a turn is no tap: push-to-talk, which opened it, is the one judge.
            if (isinstance(stepped, Loaded) and isinstance(stepped.phase, HeldAnswer)) or any(
                act == Made("start", "push-to-talk") for act in acts
            ):
                taps = Taps()
            pressed = replace(desk, models=stepped, taps=taps)
            if tapped is None:
                return pressed, acts
            toggled_desk, more = _chosen(pressed, toggled(pressed.chosen, tapped), "tap")
            return toggled_desk, (*acts, *more)


@dataclass(frozen=True)
class Opens:
    """The follow-up window opens, over Right Shift as it is: up, or down as what may yet be the exit gesture."""

    push_to_talk: PushToTalkUnderVoice


def answerable(desk: Desk, to: Spoken, asked: tuple[str, ...]) -> Opens | Unopened:
    """Whether hands' words, played out `to` where they went having `asked` the user what they did, open the follow-up
    window at `desk`, or why none opens.

    [LAW:single-enforcer] the one decision of it, for each time hands stops speaking and for the quiet before it, so the
    desk hears the room in the quiet where the window would open were hands to say no more. The sender may have more: words
    after a question can answer it ("Why did it fail? The cache was stale."), and the stop, which judges them all, then
    opens none, and what the quiet heard goes with it. The first reason that holds is the one recorded: a desk that can hear
    nothing says so before where hands spoke, and where it spoke before what it asked."""
    if not desk.attached:
        return "deaf desk"
    if isinstance(desk.models, Loading):
        return "loading"
    if to != "desk":
        return to
    if not _window_opens_in(desk.mode):
        return "conversation"
    if not asked:
        return "not asked"
    match desk.phase:
        case Resting():
            return Opens(Idle())
        # A short Shift press spanning the last sample can still be part of the exit gesture.
        case ByHand(push_to_talk=Arming() | Typing() as down):
            return Opens(down)
        case ByHand() | HeldAnswer() | InWindow() | Starting() | Woke() | ByVoice():
            return "busy"


def _window_opens_in(mode: ListeningMode) -> bool:
    """Whether the follow-up window opens in `mode`: off and under the wake word, never in conversation mode, where
    speech alone opens every turn.

    [LAW:single-enforcer] the one rule of it, for a window opening and for one kept across a change of mode."""
    match mode:
        case "off" | "wake word":
            return True
        case "conversation":
            return False


def _played_out(desk: Desk, played: PlayedOut) -> tuple[Desk, tuple[Act, ...]]:
    """The desk once hands' words at it have played out, its sender with more to say (`DeskQuiet`) or done
    (`HandsStoppedSpeaking`), and what became of the follow-up window they could open, as `answerable` decides."""
    match played:
        # The quiet is published only at a desk that hears, so the words in it were spoken to the desk.
        case DeskQuiet(asked=asked):
            return _quiet(desk, isinstance(answerable(desk, "desk", asked), Opens)), ()
        case HandsStoppedSpeaking(at=at, to=to, asked=asked):
            match answerable(desk, to, asked):
                case Opens(push_to_talk=down):
                    window = FollowUpWindow(desk.mode, at + FOLLOW_UP_WINDOW_SECONDS)
                    disarm = (Made("disarm", "push-to-talk"),) if isinstance(down, Arming) else ()
                    opened = FollowUpWindowOpened(FollowUpWindowOver(window.until), asked)
                    return replace(desk, models=Loaded(InWindow(window, down))), (*disarm, opened)
                case why:
                    return _quiet(desk, False), (NoFollowUpWindow(why, asked),)


def _quiet(desk: Desk, quiet: bool) -> Desk:
    """`desk` at rest, in the quiet after hands' words or out of it; anywhere but at rest, as it is, since only a desk at
    rest has a quiet: anything open already says what the room is heard for."""
    match desk.models:
        case Loaded(phase=Resting(mode=mode)):
            return replace(desk, models=Loaded(Resting(mode, quiet)))
        case _:
            return desk


def _told(desk: Desk, heard: Heard) -> tuple[Desk, tuple[Act, ...]]:
    match desk.models:
        case Loading():
            # At off, as a desk whose models load is, the room opens nothing.
            return desk, ()
        case Loaded(phase=was):
            phase, acts = _heard(was, heard, TurnId(desk.turns + 1))
            # [LAW:one-source-of-truth] the number spent is the one the turn the phase holds now carries, so the count
            # follows the turns and not a second decision of whether one opened.
            turn = turn_of(phase)
            return replace(desk, models=Loaded(phase), turns=desk.turns if turn is None else turn.id), acts


def toggled(mode: ListeningMode, key: TapKey) -> ListeningMode:
    """The mode a triple tap of `key` sets from `mode`: its own, or off from its own."""
    own: Listens = "wake word" if key == "right command" else "conversation"
    return "off" if mode == own else own


def _abandon(phase: Phase) -> tuple[Act, ...]:
    match phase:
        case Starting(by=by):
            return (Made("disarm", _trigger(by)),)
        case Woke() | ByVoice():
            return (Made("drop", _trigger(phase.by)),)
        case Resting() | InWindow() | ByHand() | HeldAnswer():
            return _key_event(phase, TapInterrupted())[1]


def _key_event(phase: Phase, event: KeyEvent) -> tuple[Phase, tuple[Act, ...]]:
    mode = mode_of(phase)
    match phase:
        case Resting(quiet=True) if not isinstance(event, Pressed):
            return phase, ()
        case InWindow() | Starting() | Woke() | ByVoice():
            return _over_voice(phase, event)
        case Resting():
            push_to_talk, moves = push_to_talk_step(Idle(), event)
        case HeldAnswer(push_to_talk=down) | ByHand(push_to_talk=down):
            push_to_talk, moves = push_to_talk_step(down, event)
            if isinstance(phase, HeldAnswer) and isinstance(push_to_talk, Talking):
                return phase, ()
    made = tuple(
        Made(move, phase.opener if isinstance(phase, HeldAnswer) and move != "arm" else "push-to-talk")
        for move in moves
    )
    match push_to_talk:
        case Idle():
            return Resting(mode), made
        case Arming() | Talking() | Typing():
            return ByHand(mode, push_to_talk), made


def _over_voice(phase: InWindow | Starting | Woke | ByVoice, event: KeyEvent) -> tuple[Phase, tuple[Act, ...]]:
    """Right Shift under what the voice has open: nothing until it is held long enough to mean talk, so Shift typing a
    capital leaves the voice's turn as it is. A hold continues an answer already in progress as the same clip."""
    push_to_talk, _ = push_to_talk_step(phase.push_to_talk, event)
    match push_to_talk:
        case Talking() if isinstance(phase, ByVoice):
            return HeldAnswer(mode_of(phase), push_to_talk, _trigger(phase.by)), ()
        case Talking():
            # A wake with no question is still waiting. Arming over it directly would send an empty request.
            leave = _left(phase) if isinstance(phase, Woke) else ()
            return ByHand(mode_of(phase), push_to_talk), (*leave, Made("arm", "push-to-talk"), Made("start", "push-to-talk"))
        case Idle() | Arming() | Typing():
            return replace(phase, push_to_talk=push_to_talk), ()


def _rest(
    mode: ListeningMode, push_to_talk: PushToTalkUnderVoice, *left: Act
) -> tuple[Resting | ByHand, tuple[Act, ...]]:
    """Where the desk is once what the voice had open is `left`: resting, or with Right Shift down, which a press still
    arming arms for itself, so push-to-talk goes on to open its turn."""
    match push_to_talk:
        case Idle():
            return Resting(mode), left
        case Arming():
            return ByHand(mode, push_to_talk), (*left, Made("arm", "push-to-talk"))
        case Typing():
            return ByHand(mode, push_to_talk), left


def _chosen(desk: Desk, now: ListeningMode, by: Chooser) -> tuple[Desk, tuple[Act, ...]]:
    """The desk once `by` chose `now`, and what it does: while its models load, nothing, the choice held until they are
    loaded, since nothing hears the room before then."""
    if (unavailable := desk.unavailable_for(now)) is not None:
        return desk, (WakeRefused(unavailable),) if by == "tap" else ()
    match desk.models:
        case Loading() as loading:
            return replace(desk, models=replace(loading, chosen=now, by=by)), ()
        case Loaded(phase=phase):
            changed, acts = _change_mode(phase, now, by)
            return replace(desk, models=Loaded(changed)), acts


def _change_mode(phase: Phase, now: ListeningMode, by: Chooser) -> tuple[Phase, tuple[Act, ...]]:
    was = mode_of(phase)
    if now == was:
        return phase, ()
    changed = ModeChanged(was, now, by)
    match phase:
        case Resting():
            return Resting(now), (changed,)
        # A push-to-talk turn goes on as it is, in the new mode.
        case ByHand() | HeldAnswer():
            return replace(phase, mode=now), (changed,)
        # The follow-up window, and speech begun in it, go on into a mode the window opens in, and close into any other.
        case InWindow(window=window) if _window_opens_in(now):
            return replace(phase, window=replace(window, mode=now)), (changed,)
        case Starting(by=FollowUpWindow() as window) if _window_opens_in(now):
            return replace(phase, by=replace(window, mode=now)), (changed,)
        case InWindow() | Starting() | Woke() | ByVoice():
            rest, left = _rest(now, phase.push_to_talk, *_left(phase))
            return rest, (*left, changed)


def _left(phase: Resting | InWindow | Starting | Woke | ByVoice) -> tuple[Act, ...]:
    """Send only a turn with speech. Drop a wake still waiting for a question."""
    match phase:
        case Starting(by=by):
            return (Made("disarm", _trigger(by)),)
        case Woke():
            return (Made("drop", "wake word"),)
        case ByVoice():
            return (Made("stop", _trigger(phase.by)),)
        case Resting() | InWindow():
            return ()


def _shut(phase: InWindow | Starting, window: FollowUpWindow) -> tuple[Phase, tuple[Act, ...]]:
    """The phase once `window` has closed over `phase`: back in its mode, or, where speech had started in it, the follow-up
    going on, to the turn it opens or to nothing."""
    match phase:
        case InWindow(push_to_talk=push_to_talk):
            return _rest(window.mode, push_to_talk)
        case Starting(push_to_talk=push_to_talk):
            return Starting(FollowUp(window.mode), push_to_talk), ()


def _closes(window: FollowUpWindow, heard: VoiceEvent) -> bool:
    """Whether `heard` closes `window`: hands speaking again, or the window's own end, which no other window's is."""
    match heard:
        case HandsStartedSpeaking():
            return True
        case FollowUpWindowOver(until=until):
            return until == window.until
        case _:
            return False


def _heard(phase: Phase, heard: Heard, next_turn: TurnId) -> tuple[Phase, tuple[Act, ...]]:
    """The phase after `heard`, and what the desk does: a turn it opens is named `next_turn`."""
    match phase, heard:
        # Between turns, and in the window or what started in it, which is the wake word's turn once it is said.
        case Resting() | InWindow() | Starting(by=FollowUpWindow() | FollowUp()) as over, Woken(at=at) if (
            mode_of(over) == "wake word"
        ):
            return Woke(Waiting(next_turn, at), over.push_to_talk), (
                *_left(over),
                Made("arm", "wake word"),
                Made("start", "wake word"),
            )
        case Resting(mode="conversation"), SpeechStarting():
            return Starting("conversation"), (Made("arm", "conversation mode"),)
        case Resting(mode="conversation"), SpeechStarted(at=at):
            return ByVoice("conversation", Speaking(next_turn, at)), (
                Made("arm", "conversation mode"),
                Made("start", "conversation mode"),
            )
        case Resting(mode=mode, quiet=True), HandsStartedSpeaking():
            return Resting(mode), ()
        case InWindow(window=window, push_to_talk=push_to_talk), SpeechStarting():
            return Starting(window, push_to_talk), (Made("arm", "follow-up window"),)
        case InWindow(window=FollowUpWindow(mode=mode), push_to_talk=push_to_talk), SpeechStarted(at=at):
            return ByVoice(FollowUp(mode), Speaking(next_turn, at), push_to_talk), (
                Made("arm", "follow-up window"),
                Made("start", "follow-up window"),
            )
        case InWindow(window=window) | Starting(
            by=FollowUpWindow() as window
        ) as over, HandsStartedSpeaking() | FollowUpWindowOver() if _closes(window, heard):
            return _shut(over, window)
        case Starting(by="conversation", push_to_talk=push_to_talk), SpeechStarted(at=at):
            return ByVoice("conversation", Speaking(next_turn, at), push_to_talk), (Made("start", "conversation mode"),)
        case Starting(by=FollowUpWindow(mode=mode) | FollowUp(mode=mode), push_to_talk=push_to_talk), SpeechStarted(
            at=at
        ):
            return ByVoice(FollowUp(mode), Speaking(next_turn, at), push_to_talk), (Made("start", "follow-up window"),)
        case Starting(by=FollowUpWindow() as window, push_to_talk=push_to_talk), SpeechStopped():
            # A start that came to nothing, a cough or the room: the window goes on until it closes.
            return InWindow(window, push_to_talk), (Made("disarm", "follow-up window"),)
        case Starting(by="conversation" | FollowUp() as by, push_to_talk=push_to_talk) as starting, SpeechStopped():
            return _rest(_mode(by), push_to_talk, *_left(starting))
        case (
            Woke() | ByVoice(),
            SpeechStarting() | SpeechStarted() | SpeechStopped() | TurnEnded() | MaxSpeechTimeout() | NoInputTimeout(),
        ):
            return _in_turn(phase, heard)
        case _:
            return phase, ()


def _in_turn(phase: Woke | ByVoice, told: Told) -> tuple[Phase, tuple[Act, ...]]:
    """What a turn the voice opened is told, by the rules of its end (`voiceturn.step`): what they decide the desk makes
    of it, ending it by the move that names how, with the trigger that opened it."""
    match voiceturn.step(phase.turn, told):
        # The phase is the turn the rules made of it, whole.
        case Judging(turn=speaking) as judging:
            return _holding(phase.by, phase.push_to_talk, speaking), (judging,)
        case Going(turn=turn):
            return _holding(phase.by, phase.push_to_talk, turn), ()
        case Ended(how=how):
            return _rest(mode_of(phase), phase.push_to_talk, Made(how, _trigger(phase.by)))


def _holding(by: Listens | FollowUp, push_to_talk: PushToTalkUnderVoice, turn: Turn) -> Woke | ByVoice:
    """The phase of a turn the voice has open: a wake's, waiting for what is asked, or one with speech in it."""
    match turn:
        case Waiting():
            return Woke(turn, push_to_talk)
        case Speaking():
            return ByVoice(by, turn, push_to_talk)


def turn_of(phase: Phase) -> Turn | None:
    """The turn the voice has open at `phase`, if it has one."""
    match phase:
        case Woke(turn=turn) | ByVoice(turn=turn):
            return turn
        case _:
            return None
