"""The brain's newest main turn as a restart hands it from one run of hands to the next.

A restart is an exec in the same process. The brain resumes the conversation it was in and sends no turn of it until it is
spoken to, so the run after forks its side questions from the turn the run before heard, handed across the exec with the
newest login the brain sent. Only memory ever holds it (hands/daemon/sharedmemory.py).
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import cast

from hands.brain.fork import Credential, Held, Newest, Turn
from hands.brain.session import SessionView
from hands.core.session import SessionId
from hands.core.wire import Answered, Garbled, Message, Written, serialized, whole_reply
from hands.sessions.wide import Fact


@dataclass(frozen=True)
class Handed:
    """The newest main turn of the conversation the brain was in as a run ended, and the newest login the brain sent."""

    session: SessionId
    turn: Turn
    credential: Credential | None

    @property
    def credential_from(self) -> str | None:
        """The exchange its login was heard on, which says the login without the secret: none where the brain sent none."""
        return None if self.credential is None else self.credential.exchange


@dataclass(frozen=True)
class Unreadable:
    """A handover of the brain's turn the run after cannot read, and why: it starts as one handed none does."""

    why: str


# [LAW:types-are-the-program] what a run was handed of the brain's turn: one to fork from, one it cannot read, or none, as
# a first start is and a restart by a run that held none.
type HandedIn = Handed | Unreadable | None


@dataclass(frozen=True)
class Handing:
    """What a run hands the run after it of the brain's turns: the newest of the conversation the brain is in, none where
    the run holds no turn of it; and how many it drops, the turns of other conversations, which no run after is handed."""

    handed: Handed | None
    dropped: int


class UnreadableHandover(Exception):
    """Bytes that are no handover of the brain's newest turn. Its message says what is wrong with them and never what they
    hold: a handover carries the brain's login."""


def handed_bytes(handed: Handed) -> bytes:
    """[LAW:one-source-of-truth] the one layout of a handover, which `read_handed` reads back: a line of JSON, then the
    turn's body as the proxy received it, byte for byte. Its login crosses with it, in memory alone."""
    turn, credential = handed.turn, handed.credential
    head = {
        "session": handed.session,
        "exchange": turn.exchange,
        "path": turn.path,
        "headers": [[name, value] for name, value in turn.headers],
        # The reply as the API sends one whole, so the reader of one reads it back (tests/test_wire.py).
        "reply": None if turn.reply is None else serialized(Written(turn.reply, streamed=False))[1].decode(),
        # A triple, as a pair is a header: a sequence pattern reads it back as it is typed, where one of a mapping cannot.
        "credential": None if credential is None else [credential.exchange, credential.header, credential.value],
    }
    # JSON escapes every newline inside it, so the first is the one that ends the line.
    return json.dumps(head).encode() + b"\n" + turn.body


def read_handed(data: bytes) -> Handed:
    """[LAW:parse-dont-validate] the handover `handed_bytes` laid out; UnreadableHandover for bytes that are none."""
    line, ended, body = data.partition(b"\n")
    if not ended:
        raise UnreadableHandover("it has no line of JSON before its turn's body")
    try:
        head: object = json.loads(line)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise UnreadableHandover(f"its first line is not JSON: {error}") from error
    # A mapping pattern reads only what is typed a mapping.
    if not isinstance(head, dict):
        raise UnreadableHandover(f"its first line is JSON's {type(head).__name__}, not an object")
    fields = cast(dict[str, object], head)
    match fields:
        case {
            "session": str() as session,
            "exchange": str() as exchange,
            "path": str() as path,
            "headers": list() as headers,
            "reply": reply,
            "credential": credential,
        }:
            turn = Turn(exchange, path, tuple(map(_header, cast(list[object], headers))), body, _reply(reply))
            return Handed(SessionId(session), turn, _credential(credential))
        case _:
            # The names of its fields alone: their values may hold the login.
            raise UnreadableHandover(
                f"its first line lacks a field of a handover or has one of the wrong type: {sorted(fields)}"
            )


def _header(pair: object) -> tuple[str, str]:
    match pair:
        case [str() as name, str() as value]:
            return name, value
        case _:
            raise UnreadableHandover("a header of its turn is not a name and a value")


def _reply(given: object) -> Message | None:
    match given:
        case None:
            return None
        case str() as text:
            # Read as the proxy reads a reply sent whole.
            whole = whole_reply(text.encode()).body
        case _:
            raise UnreadableHandover("its turn's reply is neither none nor a message as the API sends one")
    match whole:
        case Written(message=message):
            return message
        case Garbled(reason=reason):
            raise UnreadableHandover(f"its turn's reply cannot be read: {reason}")
        case Answered():
            raise UnreadableHandover("its turn's reply is no message")


def _credential(given: object) -> Credential | None:
    match given:
        case None:
            return None
        # [LAW:single-enforcer] a login as `Credential.heard` reads one off the wire, or none at all.
        case [str() as exchange, str() as header, str() as value] if (
            heard := Credential.heard(exchange, ((header, value),))
        ) is not None:
            return heard
        case _:
            raise UnreadableHandover("its credential is neither none nor a login's exchange, header and value")


def handing(session: SessionId, held: Held) -> Handing:
    """What a run hands on of what its Newest `held`, the brain in conversation `session`: the newest turn of that
    conversation with the newest login, and none of any other conversation's."""
    turn = held.turns.get(session)
    return Handing(
        None if turn is None else Handed(session, turn, held.credential), sum(1 for of in held.turns if of != session)
    )


def start_facts(given: HandedIn) -> dict[str, Fact]:
    """[LAW:nothing-unseen] what a run was handed of the brain's turn, as its start says it: taken, the turn of which
    conversation, and the exchange its login was heard on; unreadable, and why; or none."""
    match given:
        case Handed(session=session, turn=turn) as handed:
            return {
                "brain_handover": "taken",
                "brain_handover_session": session,
                "brain_handover_exchange": turn.exchange,
                "brain_handover_credential_from": handed.credential_from,
            }
        case Unreadable(why=why):
            return {"brain_handover": "unreadable", "brain_handover_why": why}
        case None:
            return {"brain_handover": "none"}


@dataclass(frozen=True)
class _Made:
    """The run's one Newest, and the session it was made on, which says the conversation the brain is in."""

    session: SessionView
    newest: Newest


class Carried:
    """[LAW:one-source-of-truth] the brain's newest main turn as restarts carry it from one run of hands to the next, made
    before a run from what the run before handed it, as `ListeningModes` is from its listening mode. What the run hands
    on is read from the run's Newest whenever it is asked, never kept beside it: what it was handed, until it makes one."""

    def __init__(self, given: HandedIn) -> None:
        # The start reports what crossed even after the brain replaces it.
        self.start_facts: Mapping[str, Fact] = start_facts(given)
        self._handed = given if isinstance(given, Handed) else None
        # [LAW:no-ambient-temporal-coupling] the run's one Newest once it is made: none while the run starts.
        self._made: _Made | None = None

    def newest(self, session: SessionView) -> Newest:
        """[LAW:single-enforcer] the run's one Newest: holding the turn the run before handed from its first moment, and
        from then on what the run hands on. A run makes one, and a second is refused: it would start again from what was
        handed, dropping every turn the first heard."""
        if self._made is not None:
            raise RuntimeError("a run makes one Newest, and has made it")
        handed = self._handed
        newest = Newest(session, Held() if handed is None else Held({handed.session: handed.turn}, handed.credential))
        self._made = _Made(session, newest)
        # [LAW:carrying-cost] The startup frames still own this carrier. Only Newest needs the full turn now.
        self._handed = None
        return newest

    def handing(self) -> Handing:
        """What this run hands the run after it, were it to restart now: what it was handed, while it has made no Newest."""
        match self._made:
            case None:
                return Handing(self._handed, 0)
            case _Made(session=session, newest=newest):
                return handing(session.id(), newest.held())
