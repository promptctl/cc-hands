"""The session registry as tests build it. Tests import it as fixtures.sessionregistry; the stand-in daemon, a process
of its own that cannot import conftest, imports it as sessionregistry."""

from collections.abc import Awaitable, Callable, Sequence
from functools import partial
from typing import Protocol

from hands.core.effects import Input, Type
from hands.core.tmux import Keyboard
from hands.sessions.reader import Reader
from hands.sessions.tail import Tails
from hands.sessions.registry import Sessions, unread, untyped

# The registry's own stand-ins for a typist and a keyboard reader, typed as its constructor takes them: an async
# function's own type carries an implicit Any in its coroutine.
_typist: Callable[[Type[Input]], Awaitable[None]] = untyped
_keyboards: Callable[[Sequence[int]], Awaitable[list[Keyboard]]] = unread

# [LAW:locality-or-seam] the one place tests build the session registry, so a change to its constructor is one edit here.
# A test passes, by the constructor's own names, what its behavior rests on: the clock it runs on, the audit it reads,
# its typist or sinks. The clock has no default: a test on the machine's clock names SYSTEM, where the clock boundary
# sees it. Left unannotated on purpose: `partial[Sessions]` would stop pyrefly checking those names and types.
new_sessions = partial(Sessions, record=lambda _: None, typist=_typist, keyboards=_keyboards)



class ReadsSessions(Protocol):
    def read(self) -> Awaitable[None]: ...


def reader_for(sessions: Sessions) -> ReadsSessions:
    return Reader(sessions, Tails(sessions), sessions.apply)
