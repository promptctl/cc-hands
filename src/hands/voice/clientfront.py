"""The last session a person opened over their live call, as observed by the hub."""

from collections.abc import Callable
from dataclasses import dataclass

from hands.clock import Clock
from hands.core.front import ClientSessionOpened, FrontUnread, InFront
from hands.core.place import ClientCall
from hands.core.session import identifier
from hands.sessions.hostregistry import Connected, HostRegistry, Observation
from hands.sessions.hostreport import HostName
from hands.sessions.overview import SessionRef


@dataclass(frozen=True)
class _Opened:
    call: ClientCall
    ref: SessionRef
    membership: str
    at: str


class ClientViews:
    def __init__(
        self,
        registry: HostRegistry,
        admitted: Callable[[HostName, int], bool],
        current: Callable[[], ClientCall | None],
        clock: Clock,
    ) -> None:
        self._registry = registry
        self._admitted = admitted
        self._current = current
        self._clock = clock
        self._last: _Opened | None = None

    def _live(self, ref: SessionRef) -> tuple[Connected, Observation] | None:
        seen = self._registry.locate(ref["host"], ref["session_id"])
        if seen is not None and isinstance(seen[0], Connected) and self._admitted(ref["host"], seen[0].epoch):
            return seen[0], seen[1]
        return None

    def opened(self, call: ClientCall, ref: SessionRef, membership: str) -> None:
        if self._current() == call:
            seen = self._live(ref)
            self._last = (
                _Opened(call, ref, membership, self._clock.wall().isoformat())
                if seen is not None and seen[1].membership == membership
                else None
            )

    def front(self, call: ClientCall) -> InFront:
        last = self._last
        if last is not None and self._current() == last.call == call:
            seen = self._live(last.ref)
            if seen is not None and seen[1].membership == last.membership:
                session = seen[1].session
                return ClientSessionOpened(last.ref["host"], session.id, identifier(session.cwd, session.name), last.at)
        return FrontUnread("no live session opened on this call")
