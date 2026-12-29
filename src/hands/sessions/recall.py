"""What was said, sent, answered, and called, read back out of the audit log: for `hands recall` to put in front of the
brain, and for the conversation page to show (`hands.voice.conversationpage`).

The log is the long memory [LAW:one-source-of-truth]: the user's words are its Transcribed lines, hands' words its
Replied lines, what was typed into a session its Typing lines (and a TypingFailed after one that never arrived, or a
TypingUnconfirmed after one that may have), how
a permission was answered the Reply an applied event performed for a PermissionRequested, and each tool hands called its
`tool.run` event. Nothing here keeps a record of its own; it folds the log's lines into moments, oldest first.
"""

import json
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Literal, cast

from hands.core.session import identifier
from hands.sessions.audit import batches

# How much of a permission's tool input a moment shows: enough to know the command, never a whole file being written.
INPUT_CHARS = 300
UNCERTAIN = "maybe sent to"


# What a moment is: the user's words, hands' words, words typed into a session, a session's request answered, or a tool
# hands called.
Kind = Literal["heard", "said", "sent", "answered", "called"]


@dataclass(frozen=True)
class Moment:
    """One thing said, sent, answered, or called: when, what kind, who said it or where it went ("You", "Hands",
    "sent to billing", "allowed in billing", "called set_listening_mode"), and what."""

    at: datetime
    kind: Kind
    heading: str
    text: str
    uncertain: bool = False


@dataclass(frozen=True)
class Recalled:
    """The newest moments that hold every word asked for, oldest first, and what the reading took: the log's lines, those
    that could not be read, the time of the oldest line read (None for an empty log), the moments they held, and how many of
    those held every word."""

    moments: tuple[Moment, ...]
    lines: int
    unreadable: int
    since: datetime | None
    found: int
    matched: int
    unmatched_receipt: bool


@dataclass(frozen=True)
class _Said:
    """A moment before its session is named: `verb` and `session` make its heading, or `verb` alone for none."""

    at: datetime
    kind: Kind
    verb: str
    session: str | None
    text: str
    label: str | None = None
    attempt: str | None = None


def recall(directory: Path, words: Iterable[str], most: int, *, kind: Kind | None = None) -> Recalled:
    """The `most` newest moments in the log at `directory` whose heading or text holds every one of `words`, in any case."""
    wanted = tuple(word.casefold() for word in words)
    reading = Reading()
    folded = Moments()
    for batch in batches(directory):
        reading.feed(batch.lines, folded)
        # [LAW:no-silent-failure] A fresh terminal cannot wait for a writer
        # to finish. Never use an unterminated receipt as evidence.
        if batch.incomplete:
            reading.lines += 1
            reading.unreadable += 1
    # What hands called is no part of what was said: its moments are the conversation page's.
    found = [moment for moment in folded.moments() if moment.kind != "called" and (kind is None or moment.kind == kind)]
    matched = [
        moment for moment in found if all(word in f"{moment.heading} {moment.text}".casefold() for word in wanted)
    ]
    return Recalled(
        tuple(matched[-most:] if most > 0 else ()),
        reading.lines,
        reading.unreadable,
        reading.since,
        len(found),
        len(matched),
        folded.unmatched_receipt,
    )


class Reading:
    """The log's lines as entries, one at a time, counting the lines, the ones that could not be read, and the oldest time."""

    def __init__(self) -> None:
        self.lines = 0
        self.unreadable = 0
        self.since: datetime | None = None

    def feed(self, lines: Iterable[str], target: "Moments") -> None:
        """Read each complete record independently, including after a torn write."""
        for line in lines:
            self.lines += 1
            try:
                parsed: object = json.loads(line)
                if not isinstance(parsed, dict):
                    raise ValueError("Expected an audit record.")
                at = target.take(cast(Mapping[str, object], parsed))
            except ValueError:
                self.unreadable += 1
                continue
            if self.since is None:
                self.since = at


class Moments:
    """The `kept` newest moments of the log's lines taken so far (every one, for None), oldest first, each session as
    hands speaks it, by its project and the last name the run gave it; by its id when the run never saw it join.

    A send seen to fail later is said again where it was, and a session named or seen to join is spoken again wherever it
    went: `changes` counts every moment added and every such change, so a reader holding the moments as they were at one
    count knows them as they are while it stands.
    """

    def __init__(self, kept: int | None = None) -> None:
        self._projects: dict[str, Path] = {}
        self._names: dict[str, str] = {}
        self._asked: dict[str, str] = {}
        self._said: deque[_Said] = deque(maxlen=kept)
        # How many moments have been taken, so the oldest still kept is moment `taken - len(said)`.
        self._taken = 0
        # The moment each send still kept and not yet seen to fail is, by the Typing line's effect, which a TypingFailed
        # or a TypingUnconfirmed repeats; oldest first, as they were taken.
        self._sending: dict[str, int] = {}
        # The same spoken receipt can be replayed after its send has settled.
        self._attempts: set[str] = set()
        self.unmatched_receipt = False
        self.changes = 0

    def take(self, entry: Mapping[str, object]) -> datetime:
        """Fold one record and return the time it was written."""
        stamp = entry.get("at")
        if not isinstance(stamp, str):
            raise ValueError("Missing audit time.")
        when = datetime.fromisoformat(stamp)
        match entry:
            # A session goes by the title hands gave it, the one it was found with, or the user's own /rename.
            case {
                "type": "WideEvent",
                "event": "hook",
                "facts": {
                    "session": str(session),
                    "name": {"type": "NameGiven", "name": str(name)} | {"type": "NameWithheld", "held": str(name)},
                },
            } | {"type": "WideEvent", "event": "name.judged", "facts": {"session": str(session), "before": str(name)}}:
                self._changed(self._names, session, name)
            case {
                "type": "WideEvent",
                "event": "applied",
                "facts": {"applied": object() as applied, "effects": object() as effects},
            }:
                if not isinstance(effects, list):
                    raise ValueError("Expected a list of applied effects.")
                match applied:
                    # Every event that carries a session's membership says where it works.
                    case {"membership": {"id": str(session), "cwd": str(cwd)}}:
                        self._changed(self._projects, session, Path(cwd))
                    case {"type": "PermissionRequested", "request": str(request), "on": object() as on}:
                        self._asked[request] = _blocker(on)
                    case _:
                        pass
                for performed in cast(list[object], effects):
                    match performed:
                        # A reply to a hook no request was seen for, as a Stop's is, answers no permission.
                        case {
                            "outcome": ("ok" | "failed") as result,
                            "effect": {
                                "type": "Reply",
                                "session": str(session),
                                "request": str(request),
                                "reply": object() as reply,
                            },
                        } if request in self._asked:
                            if (answer := _answer(reply)) is not None:
                                verb, told = answer
                                if result == "failed":
                                    verb, told = "answer undelivered", ". Check the terminal."
                                self._add(
                                    _Said(
                                        when,
                                        "answered",
                                        f"{verb} in",
                                        session,
                                        f"{self._asked.pop(request)}{told}",
                                    )
                                )
                        case _:
                            pass
            case {
                "type": "WideEvent",
                "event": "tool.run",
                "outcome": str(outcome),
                "error": object() as error,
                "facts": {
                    "tool": str(tool),
                    "called": {"arguments": object() as arguments, "result": object() as result},
                },
            }:
                self._add(
                    _Said(
                        when,
                        "called",
                        f"called {tool}",
                        None,
                        _call(arguments, outcome, result, error),
                    )
                )
            case {"type": "Transcribed", "text": str(text)}:
                self._add(_Said(when, "heard", "You", None, text))
            # A turn hands ended without a word said nothing.
            case {"type": "Replied", "text": str(text)} if text.strip():
                self._add(
                    _Said(when, "said", "Hands (interrupted)" if entry.get("interrupted") else "Hands", None, text)
                )
            # A reviewed attempt starts uncertain, including when the app exits
            # mid-write. Older logs recorded sends without an explicit confirmation.
            case {
                "type": "Typing",
                "effect": {"session": str(session), "input": object() as typed} as effect,
            }:
                text = _typed(typed)
                attempt, label = _reviewed(effect)
                if attempt is not None and attempt in self._attempts:
                    return when
                sending = json.dumps(effect, sort_keys=True)
                # Taken out first, so a send made again goes to the back, where the newest are.
                self._sending.pop(sending, None)
                self._sending[sending] = self._taken
                verb = UNCERTAIN if attempt is not None else "sent to"
                self._add(_Said(when, "sent", verb, session, text, label, attempt))
            case {
                "type": "WideEvent",
                "event": "session.action",
                "facts": {
                    "action_id": str(attempt),
                    "session": str(session),
                    "status": "unwritten",
                    "draft": str(label),
                    "refusal": str(reason),
                },
            } if attempt not in self._attempts:
                # [LAW:one-source-of-truth] Only refusals before dispatch have no
                # terminal attempt. A spoken status can never confirm a write.
                self._add(_Said(when, "sent", "not sent to", session, reason, label, attempt))
            case {"type": "TypingConfirmed", "effect": object() as effect}:
                match effect:
                    case {"type": "QueueSubmission"}:
                        self._settled(effect, "queued for", "")
                    case _:
                        self._settled(effect, "sent to", "")
            case {"type": "TypingFailed", "effect": object() as effect, "reason": str(reason)}:
                self._settled(effect, "not sent to", f", because: {reason}")
            case {"type": "TypingUnconfirmed", "effect": object() as effect, "reason": str(reason)}:
                self._settled(effect, UNCERTAIN, f", which was never confirmed: {reason}")
            case _:
                pass
        return when

    def _settled(self, effect: object, verb: str, why: str) -> None:
        """The send the Typing line of `effect` took, while it is kept, said again as `verb`, with `why` behind it."""
        if (taken := self._sending.pop(json.dumps(effect, sort_keys=True), None)) is not None:
            index = taken - (self._taken - len(self._said))
            before = self._said[index]
            after = replace(before, verb=verb, text=f"{before.text}{why}")
            if after != before:
                self._said[index] = after
                self.changes += 1
        elif isinstance(effect, dict):
            # [LAW:no-silent-failure] Rotation or a failed append can leave a
            # receipt without its attempt. A duplicate for a known attempt is harmless.
            attempt, _ = _reviewed(cast(Mapping[str, object], effect))
            if attempt is not None and attempt not in self._attempts:
                self.unmatched_receipt = True

    def moments(self) -> list[Moment]:
        """The moments kept, oldest first."""
        return [
            Moment(
                each.at,
                each.kind,
                each.verb
                if each.session is None
                else f"{each.verb} {each.label or _spoken(each.session, self._projects, self._names)}",
                each.text,
                uncertain=each.verb == UNCERTAIN,
            )
            for each in self._said
        ]

    def _add(self, said: _Said) -> None:
        if self._said and len(self._said) == self._said.maxlen and (old := self._said[0].attempt) is not None:
            self._attempts.discard(old)
        if said.attempt is not None:
            self._attempts.add(said.attempt)
        self._said.append(said)
        self._taken += 1
        self.changes += 1
        # A send no longer kept is said again nowhere when it fails.
        oldest = self._taken - len(self._said)
        while self._sending and next(iter(self._sending.values())) < oldest:
            del self._sending[next(iter(self._sending))]

    def _changed[V](self, known: dict[str, V], session: str, value: V) -> None:
        if known.get(session) != value:
            known[session] = value
            self.changes += 1


def _spoken(session: str, projects: Mapping[str, Path], names: Mapping[str, str]) -> str:
    match projects.get(session):
        case None:
            return names.get(session, session)
        case cwd:
            return identifier(cwd, names.get(session))


def _call(arguments: object, outcome: str, result: object, error: object) -> str:
    """What a tool was given, and what it handed back, why it failed, or that it was cut off before it could."""
    given = json.dumps(arguments, ensure_ascii=False)
    match outcome, error:
        case "cancelled", _:
            return f"{given}\ncancelled"
        case _, str(why):
            return f"{given}\nfailed: {why}"
        case _:
            return f"{given}\n{json.dumps(result, ensure_ascii=False)}"


def _reviewed(effect: Mapping[str, object]) -> tuple[str | None, str | None]:
    # A reviewed destination can include a spoken draft number. Renaming
    # the session later must not rewrite what the listener authorized.
    if effect.get("type") == "Type":
        return None, None
    attempt, label = effect.get("attempt"), effect.get("label")
    if effect.get("type") not in ("Submission", "QueueSubmission") or not isinstance(attempt, str) or not attempt:
        raise ValueError("Unknown send operation or missing attempt ID.")
    return attempt, label if isinstance(label, str) else None


def _typed(typed: object) -> str:
    match typed:
        case {"type": "Text", "prompt": str(prompt)}:
            return prompt
        case {"type": "Command", "name": str(name), "args": str(args)}:
            return f"/{name} {args}"
        case {"type": "Command", "name": str(name)}:
            return f"/{name}"
        case {"type": "Key", "key": str(key)}:
            return f"the {key} key"
        case _:
            raise ValueError(f"a Typing line holds an input recall cannot read: {typed}")


def _blocker(on: object) -> str:
    match on:
        case {"type": "Permission", "tool": str(tool), "input": object() as tool_input}:
            return f"{tool} {json.dumps(tool_input, ensure_ascii=False)[:INPUT_CHARS]}"
        case {"type": "Question", "asked": list() as asked}:
            questions: list[str] = []
            for item in cast(list[object], asked):
                match item:
                    case {"question": str(question)}:
                        questions.append(question)
                    case _:
                        raise ValueError("Missing question text.")
            return " ".join(questions)
        case {"type": "Plan", "text": str(text)}:
            return f"the plan: {text[:INPUT_CHARS]}"
        case _:
            raise ValueError(f"a PermissionRequested line holds a request recall cannot read: {on}")


def _answer(reply: object) -> tuple[str, str] | None:
    """How a reply to a permission request is said, and what it told the session; None for a Withdraw, which decided
    nothing: it left the request to the session's own dialog."""
    match reply:
        case {"type": "Allow"}:
            return "allowed", ""
        case {"type": "Approve"}:
            return "approved", ""
        # Only a question is answered with input, and what the user chose is its answers, one a question asked.
        case {"type": "AllowWith", "input": {"answers": dict() as answers}}:
            return (
                "answered",
                f", chose: {'; '.join(str(answer) for answer in cast(dict[str, object], answers).values())}",
            )
        case {"type": "Deny", "message": str(message)}:
            return "denied", f", told: {message}"
        # A refusal hands sent as it ended the turn the request was part of: the turn ended with it.
        case {"type": "DenyAndInterrupt", "message": str(message)}:
            return "denied and stopped", f", told: {message}"
        case {"type": "Withdraw"}:
            return None
        case _:
            raise ValueError(f"a Reply line holds a reply recall cannot read: {reply}")
