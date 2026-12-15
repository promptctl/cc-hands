"""What sessions say to the user unasked: announcements spoken as written, moments the brain explains."""

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import PurePath

from pipecat.frames.frames import DataFrame, Frame, UninterruptibleFrame

from hands.core.attention import Amount, Attention, Overlay, Route, progress_route
from hands.core.dialog import asks
from hands.core.effects import (
    Allow,
    Answers,
    Approve,
    Asking,
    Decision,
    Deny,
    Heard,
    KeepPlanning,
    ModeAfterPlan,
    Narrate,
    Progress,
    SessionGone,
    Tell,
)
from hands.core.occurrences import route as occurrence_route
from hands.core.occurrences import said as occurrence_said
from hands.core.pending import Finished, Mentioned, News, Pending, Unread, Working, went_on
from hands.core.permissions import Answered, NotWaiting, Outcome, Unfit
from hands.core.playback import hands_says
from hands.core.progress import lowered, said
from hands.core.session import Blocker, Permission, Plan, PromptId, Question, SessionId
from hands.core.summaries import bounded
from hands.core.turn import AgentTask
from hands.sessions.registry import Sessions
from hands.voice.player import LineFrame, line_frame
from hands.voice.utterance import Utterance, Utterances

# How much of what a session replied is handed to the model in one telling, however many turns it folds. Every telling
# grows the model's history toward compaction, so what is handed is bounded; a session asked to end on a concise
# overview writes far less than this.
REPLY_SHOWN = 1500

# A refused command is named by this many of its opening words.
_OPENING_WORDS = 6

Names = Callable[[SessionId], str]

# How much of a finished turn the model is asked to say, as the user set it.
_HOW_MUCH: Mapping[Amount, str] = {
    "brief": "Tell the user in a few words which session finished and the one thing it did, naming the session.",
    "full": "Tell the user what it concretely did, in your own words, in one or two spoken sentences, naming the session.",
}

# How an approved plan goes on, in the words of the choice that approved it.
_AFTER_PLAN: Mapping[ModeAfterPlan, str] = {
    "resume": ", in the mode it had before planning",
    "acceptEdits": ", with its edits accepted automatically",
    "default": ", asking you about each edit",
}


@dataclass
class Narrated(DataFrame, UninterruptibleFrame):
    """A message from hands the brain takes as a turn of its own, once no turn of the user's is waiting.

    Never put in Pipecat's context, where it would be one message with whatever the user said beside it: the brain keeps
    its own history. Kept through a barge-in, which stops what is said, not what is still to be told. `fallback` is what
    hands says as written if the brain cannot take the turn: that it could not be told, never the turn's own words.
    `session` is the one whose turn or question it tells, which is told to the user as the brain takes it, and
    `utterances` what it says of the sessions, which the brain's stage sends what it says of them with.
    """

    text: str
    fallback: str
    session: SessionId
    utterances: tuple[Utterance, ...]
    question: Asking | None = None


@dataclass
class Unprompted(DataFrame, UninterruptibleFrame):
    """Something hands has to tell of the sessions, held through the user's turn until the brain can take it.
    Kept through a barge-in: none of it has started to play. `utterances` is what hands heard that it tells,
    none for what hands has to tell of its own."""

    pending: Pending
    utterances: tuple[Utterance, ...]
    # Checked separately on every original notice, before folding finished turns.
    current: Callable[[Attention], bool] | None = None


@dataclass
class Aloud(DataFrame, UninterruptibleFrame):
    """A line hands says as written, held in hands' queue behind what it has already handed the brain, so the user
    hears a session's story in the order it happened, and sent with the frames that say what of `utterances` was heard."""

    spoken: LineFrame
    utterances: tuple[Utterance, ...]


@dataclass(frozen=True)
class AsWritten:
    """A line hands says as written."""

    spoken: LineFrame


@dataclass(frozen=True)
class InOwnWords:
    """A message from hands, telling of `session`, for the model to say in its own words; `fallback` is what hands says as
    written where the brain cannot take it."""

    text: str
    fallback: str
    session: SessionId
    question: Asking | None = None


# How something hands tells is said. [LAW:one-type-per-behavior] `sent` is the one place that decides the frames each makes.
Saying = AsWritten | InOwnWords


def sent(saying: Saying, utterances: tuple[Utterance, ...]) -> tuple[Aloud | Narrated]:
    """The frames that say `saying`, sent with what tells which of `utterances` was heard."""
    match saying:
        case AsWritten(spoken=spoken):
            # In hands' queue, in order with what it hands the brain: the brain's stage sends it with what tells it was heard.
            return (Aloud(spoken, utterances),)
        case InOwnWords(text=text, fallback=fallback, session=session, question=question):
            # The brain's stage puts the user's words ahead of hands', so it moves the focus itself as it takes the telling.
            return (Narrated(text, fallback, session, utterances, question),)


# How a session is attended to as its progress is relayed: what hands is set to say unprompted, whether the session is
# the focus, and its overlay, each read as it is.
Attending = Callable[[SessionId], Awaitable[tuple[Attention, bool, Overlay]]]


async def relay(
    sessions: Sessions,
    utterances: Utterances,
    queue_frame: Callable[[Frame], Awaitable[None]],
    attending: Attending,
    play: Callable[[Progress, Amount, Utterance], None],
    working: Callable[[], None],
) -> None:
    """Hand what the sessions say to the floor, in the order it was decided, until cancelled; progress to be played is
    handed to `play`, since text in it waits on a summary, and what a session asks never waits behind that. Progress that
    is heard is told to `working` as it comes, ahead of its summary: progress only noted makes no sound."""
    while True:
        heard = await sessions.heard()
        utterance = utterances.heard(_teller(heard), heard)
        match heard:
            case Progress(session=session):
                attention, focused, overlay = await attending(session)
                route = progress_route(attention, focused, overlay)
                # [LAW:nothing-unseen] which way progress went, and what decided it.
                utterance.annotate(attention=attention, focused=focused, overlay=overlay, route=route)
                _routed(route, heard, utterance, play, working)
            case Tell(session=session, occurrence=occurrence):
                attention, _, overlay = await attending(session)
                route = occurrence_route(attention, overlay, occurrence)
                # [LAW:nothing-unseen] whether it was said, how much of it, and what was set that decided it.
                utterance.annotate(attention=attention, overlay=overlay, route=route)
                await _mentioned(route, Tell(session, occurrence), utterance, queue_frame)
            case Narrate():
                await queue_frame(Unprompted(heard, (utterance,)))


def _teller(heard: Heard) -> SessionId:
    match heard:
        case Narrate(moment=Asking(session=session)) | Progress(session=session) | Tell(session=session):
            return session


async def _mentioned(
    route: Route, told: Tell, utterance: Utterance, queue_frame: Callable[[Frame], Awaitable[None]]
) -> None:
    match route:
        case "brief" | "full":
            await queue_frame(Unprompted(Mentioned(told.session, told.occurrence, route), (utterance,)))
        case "note":
            # [LAW:one-source-of-truth] the utterance's event in the audit log holds it, for catch_up and the log to tell.
            utterance.settle("noted")


def _routed(
    route: Route,
    progress: Progress,
    utterance: Utterance,
    play: Callable[[Progress, Amount, Utterance], None],
    working: Callable[[], None],
) -> None:
    match route:
        case "brief" | "full":
            working()
            play(progress, route, utterance)
        case "note":
            # [LAW:one-source-of-truth] the session listing says what a working session last set out to do, for the brain
            # to read when asked.
            utterance.settle("noted")


def frames(pending: Pending, names: Names) -> Saying:
    # [LAW:one-type-per-behavior] the route is the pending thing's own variant: Narrate needs a model to explain, the rest are said as written.
    match pending:
        case Narrate(moment=moment):
            return InOwnWords(
                narration(moment, names),
                f"{names(moment.session)} is waiting on you about {_what(moment.on)}.",
                moment.session,
                moment,
            )
        case Finished(session=session, news=news, amount=amount):
            name = names(session)
            return InOwnWords(
                told(session, name, news, amount), f"{name} finished {_turns(news)}, and I could not tell it.", session
            )
        case Unread(session=session):
            return AsWritten(
                line_frame(
                    hands_says(f"{names(session)} finished a turn, and I could not read it."), append_to_context=False
                )
            )
        case SessionGone(session=session):
            return AsWritten(line_frame(hands_says(f"The session {names(session)} is gone.")))
        case Mentioned(session=session, occurrence=occurrence, amount=amount):
            # Said as written: what the hook said, worded here, with nothing for a model to add.
            return AsWritten(line_frame(hands_says(occurrence_said(occurrence, names(session), amount))))
        case Working(session=session, of=of, doings=doings):
            # Said as written: what it is doing is arithmetic over its calls, with nothing for a model to add; the session
            # listing says what it last set out to do [LAW:one-source-of-truth].
            return AsWritten(
                line_frame(hands_says(f"{_doer(names(session), of)}: {said(doings)}."), append_to_context=False)
            )


def _doer(name: str, of: frozenset[PromptId] | AgentTask) -> str:
    """Who did what progress tells: the session, or its subagent, named by the job the call that started it gave it."""
    match of:
        case AgentTask(description=description):
            return f"{name}, its subagent to {lowered(description)}"
        case frozenset():
            return name


MISSING_REPORTS = "Hands could not read all of the subagents’ work."


def told(session: SessionId, name: str, news: Sequence[News], amount: Amount, *, answer_id: str = "") -> str:
    """Finished turns as the model is handed them: the last thing the session said in each, what hands read of each
    that those words may not say, what it is waiting on, which the model ends by asking, and how much of it to say.

    Only the last turn's question is put: a session that went on to another turn was answered, at the keyboard or
    by the turn that followed.
    """
    # [LAW:single-enforcer] one bound for the whole telling, shared among its turns, however many were folded into it.
    shown = REPLY_SHOWN // len(news)
    accounts = _account(news[0], shown) + "".join(
        f"{_then(before, each)}{_account(each, shown)}" for before, each in pairwise(news)
    )
    # [LAW:one-source-of-truth] A follow-up to a watched turn uses the same reference
    # as a direct answer, even when another turn finishes before the listener speaks.
    # A repeat with no new steps has a new reference but keeps the previous account.
    if not answer_id and (source := news[-1].source):
        answer_id = source.answer_id
    if answer_id:
        accounts += f"Latest answer ID for follow-up tools: {answer_id}. "
    if any(each.missing_reports for each in news):
        accounts += MISSING_REPORTS + " "
    asked = news[-1].asked
    ending = (
        f"It is waiting on the user's answer to this, so end by asking it, with what it refers to, so they can answer without looking at the screen: {asked}"
        if asked
        else "It asks the user nothing."
    )
    return (
        f"[hands] The Claude Code session {name} (id {session}) finished {_turns(news)}. {accounts}"
        f"{_HOW_MUCH[amount]} {ending}"
    )


def _account(news: News, shown: int) -> str:
    reply = (
        f"The last thing it said was:\n\n{bounded(news.reply, shown)}\n\n"
        if news.reply is not None
        else "It said nothing. "
    )
    facts = f"From its record, hands adds: {news.facts} " if news.facts else ""
    return f"{reply}{facts}"


def _then(before: News, after: News) -> str:
    return "Then it went on: " if went_on(before, after) else "Then, in the turn after that: "


def _turns(news: Sequence[News]) -> str:
    # A telling that tells more of the turn before it is not another turn.
    count = len(news) - sum(went_on(before, after) for before, after in pairwise(news))
    return "a turn" if count == 1 else f"{count} turns"


def narration(moment: Asking, names: Names) -> str:
    return f"[hands] The Claude Code session {names(moment.session)} {asks(moment.on)} Request id: {moment.request}. Name the session aloud. {_ask_user(moment.on)} Wait for the user before calling a tool."


def missed_question(name: str, on: Blocker) -> str:
    """A complete reading when the original narration never reached this listener."""
    match on:
        case Permission():
            return f"{name} wants to use {_use(on, lambda command: command)}. Allow it?"
        case Question():
            return f"{name} {asks(on)}"
        case Plan():
            return f"{name} {asks(on)}Approve this plan?"


def brain_asks(on: Permission) -> str:
    """What hands says for a permission the brain's own setup asks about, and that a yes allows it."""
    # The command said whole, however long: a yes allows exactly this, so the user hears all of it.
    return f"May I use {_use(on, lambda command: command)}? Say yes to allow it."


def brain_refused(on: Permission) -> str:
    """What hands says for a permission the user was asked and refused, when the brain said nothing after it: without it,
    silence would pass for the work done."""
    # The command named by its opening words: the user heard it whole when asked, and this only says which it was.
    return f"I did not use {_use(on, _opening)}, so that is not done."


def _opening(command: str) -> str:
    words = command.split()
    return " ".join(words[:_OPENING_WORDS]) + (" and so on" if len(words) > _OPENING_WORDS else "")


def _use(on: Permission, saying: Callable[[str], str]) -> str:
    """The use a permission is for: the command it would run, as `saying` says it, or the address it would fetch, or the
    tool and the file it would touch by name and never by path."""
    match on.input:
        case {"command": str() as command}:
            return f"{on.tool} to run {saying(command)}"
        case {"url": str() as url}:
            return f"{on.tool} on {url}"
        case {"file_path": str() as path} | {"notebook_path": str() as path}:
            return f"{on.tool} on {PurePath(path).name}"
        case _:
            return on.tool


def _ask_user(on: Blocker) -> str:
    match on:
        case Permission():
            return (
                "Tell the user in one short sentence what it wants to do, and ask whether to allow it. "
                "When they decide, call answer_permission with that request id."
            )
        case Question():
            return (
                "Read all the questions with their options together, in order, so the user can replay the full set. "
                "When they have answered all of them, call answer_question with that request id."
            )
        case Plan():
            return (
                "Tell the user in a few spoken sentences what the plan would do, not the plan itself, and ask whether to approve it. "
                "When they decide, call answer_plan with that request id."
            )


def answer_readback(outcome: Outcome, names: Names) -> str:
    match outcome:
        case Answered(session=session, on=on, decision=decision):
            return f"{_done(decision, _what(on), names(session))}."
        case NotWaiting():
            return "That request is no longer waiting for a voice answer: it was already answered, by voice or at the keyboard, or the session moved on past it."
        case Unfit(on=on, decision=decision):
            return _unfit(on, decision)


def _done(decision: Decision, what: str, name: str) -> str:
    match decision:
        case Deny():
            return f"Denied {what} for {name}"
        case Allow():
            return f"Allowed {what} for {name}"
        case Answers(chosen=chosen):
            return f"Answered {'; '.join(answer or 'nothing' for answer in chosen)} for {name}"
        case Approve(mode=mode):
            return f"Approved {what} for {name}{_AFTER_PLAN[mode]}"
        case KeepPlanning():
            return f"Sent {what} back to keep planning for {name}"


def _what(on: Blocker) -> str:
    match on:
        case Permission(tool=tool):
            return tool
        case Question():
            return "its question"
        case Plan():
            return "its plan"


def _unfit(on: Blocker, decision: Decision) -> str:
    # Handed to the model, which is what called the wrong tool or miscounted; the session still waits.
    match (on, decision):
        case (Question(asked=asked), Answers(chosen=chosen)):
            return f"Nothing was sent: it asked {len(asked)} questions and was given {len(chosen)} answers. Give one answer for each, in the order they were asked."
        case (Question(), _):
            return "Nothing was sent: that request is a question. Answer it with answer_question, or deny it with answer_permission."
        case (Plan(), _):
            return "Nothing was sent: that request is a plan. Approve it or send it back to planning with answer_plan."
        case (Permission(), _):
            return "Nothing was sent: that request is a permission. Answer it with answer_permission."
