"""What hands is about to name its sessions: the turns waiting to be judged for a name, and each name waiting for its
session's next prompt, which is the one moment a hook can hand Claude Code a title. The name waits in the spool, where
that prompt's hook takes it (hands.sessions.spool.offer_title). Until then hands lists the session by the name it
decided, so a session that went idle on the turn that moved its work on is not listed by its old name.

Claude Code holds a session's name, and the latest one set wins, whoever set it: hands keeps no copy of it
[LAW:one-source-of-truth], only a name it has decided and Claude Code has not yet been given, and the name Claude Code
held when it was decided, so a name set since, by the user's /rename, is not overwritten by an older decision: the
prompt's hook holds the name back where the newest title the transcript names after the decision is another than the
one held as it was made: Claude Code writes a session's title again as it goes on, so a title record alone is no rename.
"""

import asyncio
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol, override

from hands.clock import Clock
from hands.core.session import Membership, Session, SessionId
from hands.sessions.payload import Payload, Rejected
from hands.sessions.spool import TITLE, TitleGiven, TitleRenamed, TitleTaken, TitleUnreadable, offer_title
from hands.sessions.transcript import Held, NameRead, TranscriptEnd, held_name, session_name
from hands.sessions.wide import annotate, fail
from hands.threads import settles_off_loop

# The end of a session's reply is where it usually says how the work stands.
CLOSING_SHOWN = 1500


def closing_excerpt(closing: str) -> str:
    """The closing shown to the naming model, with a marker when its opening is omitted."""
    return closing if len(closing) <= CLOSING_SHOWN else f"(the start cut) ...{closing[-CLOSING_SHOWN:]}"


@dataclass(frozen=True)
class Finished:
    """A turn a session finished, as its Stop hook told it: what the name is judged from."""

    membership: Membership
    closing: str
    incarnation: str | None = None
    generation: int = 0
    at_stop: TranscriptEnd | None = None


@dataclass(frozen=True)
class NameGiven:
    """A name the session's prompt hook gave Claude Code, which sets the session's title."""

    name: str


@dataclass(frozen=True)
class NameWithheld:
    """A name hands decided that the session's prompt hook held back, its transcript holding a title set since: the
    user's /rename, which set `held`, the name the session has now (None where it could not be read to say)."""

    name: str
    against: str | None
    held: str | None


@dataclass(frozen=True)
class NameUnread:
    """A name hands decided that the session's prompt hook held back, its transcript not to be read to say whether a
    title was set since: it may be one the user set, and the name is never given over that."""

    name: str
    against: str | None


@dataclass(frozen=True)
class Due:
    """A name hands decided for a session, waiting for its next prompt, the name Claude Code held as it was decided, and
    how far the transcript was read to say so: with the name, which decision a prompt hook took."""

    name: str
    against: str | None
    through: int
    owner: Finished | None = None
    decision: str | None = None
    file_id: str | None = None


class Decided(Protocol):
    """The names hands decided and has not yet given, which every listing names its session by."""

    def current(self, session: SessionId, held: str | None) -> str | None: ...


    def listed(self, session: SessionId, read: NameRead) -> str | None:
        return self.current(session, read.name)


class Naming(Protocol):
    """What the spool's hearing asks of whoever names its sessions: a finished turn to judge a name by, and what a prompt
    hook did with a name left for it."""

    def finished(self, turn: Finished) -> None: ...

    async def taken(self, session: SessionId, transcript: Path, title: TitleTaken) -> None: ...


class Names(Naming, Decided):
    """The one owner of what hands means to name its sessions, between the spool's hearing and the naming task.

    [LAW:single-enforcer] the one writer of the names left in `spool` for a prompt: each is left as it is decided, and
    the prompt's hook that takes it decides, from the transcript, whether it is still the session's to give.
    """

    def __init__(self, spool: Path) -> None:
        self._spool = spool
        self._finished: asyncio.Queue[Finished] = asyncio.Queue()
        self._due: dict[SessionId, Due] = {}

    @override
    def finished(self, turn: Finished) -> None:
        """Have the session's name judged again, now that it has finished this turn."""
        # [LAW:carrying-cost] The prompt reads the excerpt alone, so queued turns can release the rest immediately.
        self._finished.put_nowait(replace(turn, closing=closing_excerpt(turn.closing)))

    async def next_finished(self) -> Finished:
        return await self._finished.get()

    async def stage(self, turn: Finished, name: str, against: Held) -> bool:
        self.rename(turn.membership.id, name, against)
        return True

    def rename(self, session: SessionId, name: str, against: Held) -> None:
        """Give the session this name at its next prompt, unless the newest title its transcript names past where
        `against`, the name Claude Code held, was read is another; a later decision replaces one not yet given."""
        # Left in the spool first, so what is due here is never a name no prompt hook can take.
        offer_title(self._spool, session, name_output(name), against.name, against.through)
        self._due[session] = Due(name, against.name, against.through)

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

    @override
    async def taken(self, session: SessionId, transcript: Path, title: TitleTaken) -> None:
        """The session's prompt hook took the decision left for it, and gave it or held it back, as its record says: that
        decision waits no more, and the prompt's event says what came of it. A decision made after the hook took its
        file is another, and waits on."""
        try:
            name = Payload(Payload(title.output).mapping("hookSpecificOutput")).text("sessionTitle")
        except Rejected as error:
            # [LAW:no-silent-failure] it took what it was left, which hands wrote: never so, unless hands is wrong.
            fail(f"the prompt hook of session {session} took a name hands cannot read: {error}")
            return
        due = self._due.get(session)
        against = None if due is None else due.against
        # The decision it took is the one due by its name and count; one whose count the hook could not read, which only a
        # hands that is wrong leaves, by its name alone.
        if due is not None and due.name == name and due.decision == title.decision and title.through in (due.through, None):
            del self._due[session]
        match title:
            case TitleGiven():
                annotate(name=NameGiven(name))
            case TitleRenamed():
                # What the user named it, for the event alone: the hook decided, from the same transcript.
                try:
                    held = await asyncio.to_thread(session_name, transcript)
                except Rejected as error:
                    held = None
                    fail(
                        f"the prompt hook of session {session} held {name!r} back over a /rename that cannot be read: {error}"
                    )
                annotate(name=NameWithheld(name, against, held))
            case TitleUnreadable():
                annotate(name=NameUnread(name, against))
                fail(
                    f"the prompt hook of session {session} held {name!r} back, its transcript not to be read to say whether it was renamed"
                )


class SessionNames(Names):
    """Publish titles for an exact hook incarnation at either the desk or a reporting host."""

    def __init__(self, spool: Path, clock: Clock, live: Callable[[SessionId], Session | None], changed: Callable[[], None]) -> None:
        super().__init__(spool)
        self.clock = clock
        self.live = live
        self.changed = changed

    def owns(self, turn: Finished) -> bool:
        member = turn.membership
        current = self.live(member.id)
        if (current is None or current.membership != member or current.generation != turn.generation
            or not turn.incarnation or not re.fullmatch(r"[a-zA-Z0-9]{8}", turn.incarnation)):
            return False
        return True

    @override
    def pending(self, session: SessionId) -> Due | None:
        due = super().pending(session)
        if due is not None and due.owner is not None and not self.owns(due.owner):
            del self._due[session]
            return None
        return due

    @override
    def listed(self, session: SessionId, read: NameRead) -> str | None:
        due = self.pending(session)
        if due is not None and due.file_id is not None and read.file_id != due.file_id:
            return read.name
        return self.current(session, read.name)

    def eligible(self, turn: Finished) -> bool:
        return self.owns(turn)

    @override
    async def stage(self, turn: Finished, name: str, against: Held) -> bool:
        if turn.incarnation is None:
            # Already installed older hooks on a local hub still consume their original offer format.
            self.rename(turn.membership.id, name, against)
            return True
        if not self.eligible(turn) or against.file_id is None:
            return False
        member = turn.membership
        decision = self.clock.token(16)
        guarded = self._spool / f"{member.id}.{member.pid}.{turn.incarnation}{TITLE}"
        prepared = self._spool / f".{decision}.prepared"

        def prepare() -> bool:
            try:
                marker = self._spool / f".{member.id}.{member.pid}.naming"
                ended = self._spool / f".{member.id}.{member.pid}.{turn.incarnation}.ended"
                if marker.read_text().strip() != turn.incarnation or ended.exists():
                    return False
                latest = held_name(member.transcript, require_file=True)
            except Rejected:
                return False
            if latest.file_id != against.file_id or latest.name != against.name or latest.through < against.through:
                return False
            offer_title(self._spool, member.id, name_output(name), against.name, against.through,
                        guarded=prepared, decision=decision, file_id=against.file_id)
            return True

        written = settles_off_loop(prepare, "preparing a session title")
        try:
            if not await asyncio.shield(written) or not self.eligible(turn):
                return False
            # Until this rename the prompt cannot take the file. Publish and register its receipt in one loop turn.
            _ = prepared.replace(guarded)
            self._due[member.id] = Due(name, against.name, against.through, replace(turn, closing=""), decision, against.file_id)
            self.changed()
            return True
        finally:
            def discard(done: asyncio.Future[bool]) -> None:
                if not done.cancelled():
                    _ = done.exception()
                prepared.unlink(missing_ok=True)

            if written.done():
                discard(written)
            else:
                written.add_done_callback(discard)


def name_output(name: str) -> Mapping[str, object]:
    """What a UserPromptSubmit hook prints to set its session's name, the title Claude Code shows on its terminal."""
    return {"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "sessionTitle": name}}


class Unnamed(Naming, Decided):
    """The naming of a host with no namer, which runs only beside the brain, on the hub: no turn is judged, as each
    Stop's event says, and no name is ever left for a prompt. promptctl-devices-so9.a72 carries a host's turns to the
    hub's namer."""

    @override
    def finished(self, turn: Finished) -> None:
        # [LAW:nothing-unseen] on the Stop's own `hook` event: each turn no namer judged.
        annotate(unnamed=turn.membership.id)

    @override
    async def taken(self, session: SessionId, transcript: Path, title: TitleTaken) -> None:
        # [LAW:no-silent-failure] a name in the spool no namer here left: another hands' that shared this home.
        fail(f"the prompt hook of session {session} took a name no namer here left: {title}")

    @override
    def current(self, session: SessionId, held: str | None) -> str | None:
        return held
