"""What hands is about to name its sessions: the turns waiting to be judged for a name, and each name waiting for its
session's next prompt, which is the one moment a hook can hand Claude Code a title. The name waits in the spool, where
that prompt's hook takes it (hands.sessions.spool.offer_title). Until then hands lists the session by the name it
decided, so a session that went idle on the turn that moved its work on is not listed by its old name.

Claude Code holds a session's name, and the latest one set wins, whoever set it: hands keeps no copy of it
[LAW:one-source-of-truth], only a name it has decided and Claude Code has not yet been given, and the name Claude Code
held when it was decided, so a name set since, by the user's /rename, is not overwritten by an older decision.
"""

import asyncio
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, override

from hands.clock import Clock
from hands.core.session import Membership, SessionId
from hands.sessions.audit import Record
from hands.sessions.payload import Payload, Rejected
from hands.sessions.spool import offer_title, withdraw_title
from hands.sessions.transcript import session_name
from hands.sessions.wide import annotate, begun, fail, unit


@dataclass(frozen=True)
class Finished:
    """A turn a session finished, as its Stop hook told it: what the name is judged from."""

    membership: Membership
    closing: str


@dataclass(frozen=True)
class NameGiven:
    """A name the session's prompt hook gave Claude Code, which sets the session's title."""

    name: str


@dataclass(frozen=True)
class NameWithheld:
    """A name hands decided and took back before the session's prompt: its title is no longer the one the name was decided
    against, but `held`, set since by the user's /rename, or none at all."""

    name: str
    against: str | None
    held: str | None


@dataclass(frozen=True)
class NameUnread:
    """A name hands decided and took back before the session's prompt, since its title could not be read: it may be one
    the user set, and the name is never given over that."""

    name: str
    against: str | None


@dataclass(frozen=True)
class Due:
    """A name hands decided for a session, waiting for its next prompt, and the name Claude Code held as it was decided."""

    name: str
    against: str | None


class Decided(Protocol):
    """The names hands decided and has not yet given, which every listing names its session by."""

    def current(self, session: SessionId, held: str | None) -> str | None: ...


class Names(Decided):
    """The one owner of what hands means to name its sessions, between the spool's hearing and the naming task.

    [LAW:single-enforcer] the one writer of the names left in `spool` for a prompt: each is left as it is decided, and
    taken back once a /rename outranks it (`keep_current`).
    """

    def __init__(self, spool: Path) -> None:
        self._spool = spool
        self._finished: asyncio.Queue[Finished] = asyncio.Queue()
        self._due: dict[SessionId, Due] = {}

    def finished(self, turn: Finished) -> None:
        """Have the session's name judged again, now that it has finished this turn."""
        self._finished.put_nowait(turn)

    async def next_finished(self) -> Finished:
        return await self._finished.get()

    def rename(self, session: SessionId, name: str, against: str | None) -> None:
        """Give the session this name at its next prompt, unless Claude Code holds another than `against` before then; a
        later decision replaces one not yet given."""
        self._due[session] = Due(name, against)
        offer_title(self._spool, session, name_output(name))

    @override
    def current(self, session: SessionId, held: str | None) -> str | None:
        """The session's name as it stands, given `held`, the one Claude Code holds: one hands has decided while Claude
        Code still holds the name it was decided against, for a session idle since its last turn gives it at no prompt;
        else `held`, which a /rename set since outranks the older decision."""
        due = self.pending(session)
        return due.name if due is not None and due.against == held else held

    def pending(self, session: SessionId) -> Due | None:
        """The name decided for the session and not yet given, left waiting for its prompt."""
        return self._due.get(session)

    def given(self, session: SessionId, output: Mapping[str, object]) -> None:
        """The session's prompt hook gave Claude Code `output`, the name left for it: it waits no more."""
        _ = self._due.pop(session, None)
        try:
            annotate(name=NameGiven(Payload(Payload(output).mapping("hookSpecificOutput")).text("sessionTitle")))
        except Rejected as error:
            # [LAW:no-silent-failure] it printed what it was left, which hands wrote: never so, unless hands is wrong.
            fail(f"the prompt hook of session {session} gave a name hands cannot read: {error}")

    async def keep_current(
        self, membership: Callable[[SessionId], Membership | None], record: Record, clock: Clock, period: float
    ) -> None:
        """Once a period until cancelled, take back each name left for a prompt that Claude Code no longer holds the name
        it was decided against for: a /rename set since outranks the older decision, and a name hands cannot read may be
        one the user set."""
        while True:
            for session, due in list(self._due.items()):
                match membership(session):
                    case None:
                        pass
                    case Membership(transcript=transcript):
                        await self._check(session, due, transcript, record, clock)
            await clock.sleep(period)

    async def _check(self, session: SessionId, due: Due, transcript: Path, record: Record, clock: Clock) -> None:
        try:
            held = await asyncio.to_thread(session_name, transcript)
        except Rejected as error:
            self._withdraw(session, due, NameUnread(due.name, due.against), str(error), record, clock)
            return
        if held != due.against:
            self._withdraw(session, due, NameWithheld(due.name, due.against, held), None, record, clock)

    def _withdraw(
        self,
        session: SessionId,
        due: Due,
        why: "NameUnread | NameWithheld",
        error: str | None,
        record: Record,
        clock: Clock,
    ) -> None:
        if self._due.get(session) is not due:
            # Given, or decided again, while its title was read.
            return
        # [LAW:nothing-unseen] one event for each name taken back, saying why.
        with unit("name.withdrawn", record, begun(clock)):
            annotate(session=session, name=why)
            if error is not None:
                fail(
                    f"cannot read the name of session {session} from its transcript, so {due.name!r} is not given: {error}"
                )
            del self._due[session]
            withdraw_title(self._spool, session)


def name_output(name: str) -> Mapping[str, object]:
    """What a UserPromptSubmit hook prints to set its session's name, the title Claude Code shows on its terminal."""
    return {"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "sessionTitle": name}}


class Naming(Protocol):
    """What the spool's hearing asks of whoever names its sessions: a finished turn to judge a name by, and a name a
    prompt hook gave."""

    def finished(self, turn: Finished) -> None: ...

    def given(self, session: SessionId, output: Mapping[str, object]) -> None: ...


class Unnamed(Naming, Decided):
    """The naming of a host with no namer, which runs only beside the brain, on the hub: no turn is judged, as each
    Stop's event says, and no name is ever left for a prompt. promptctl-devices-so9.a72 carries a host's turns to the
    hub's namer."""

    @override
    def finished(self, turn: Finished) -> None:
        # [LAW:nothing-unseen] on the Stop's own `hook` event: each turn no namer judged.
        annotate(unnamed=turn.membership.id)

    @override
    def given(self, session: SessionId, output: Mapping[str, object]) -> None:
        # [LAW:no-silent-failure] a name in the spool no namer here left: another hands' that shared this home.
        fail(f"the prompt hook of session {session} gave a name no namer here left: {output}")

    @override
    def current(self, session: SessionId, held: str | None) -> str | None:
        return held
