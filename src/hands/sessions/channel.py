"""A connection from a session host to its hub, as each end sees it: the host sends text frames, and the hub receives
them; either end may close it, and each hears how it ended.

[LAW:locality-or-seam] the seam the Reporter and the Listener meet across, whatever carries their frames: a websocket
between two machines (`hands.sessions.hostlink`), or `InProcess`, which the hub's own host reports over and the tests
run both ends on. tests/channelcontract.py holds both to what this says.
"""

import asyncio
from collections.abc import Awaitable, Callable
from typing import Protocol, runtime_checkable

from hands.sessions.hostreport import Closed, Closing, closed_by, dropped


class Ended(Exception):
    """The connection ended before a frame could be sent on it."""

    def __init__(self, closed: Closed) -> None:
        super().__init__(f"the connection ended ({closed.code}): {closed.reason}")
        self.closed = closed


class HostEnd(Protocol):
    async def send(self, frame: str) -> None:
        """Send one text frame; raises Ended once the connection has ended."""
        ...

    def ended(self, heard: Callable[[str], str | None] | None = None, /) -> Awaitable[Closed]:
        """How the connection ended, once it has: by whichever end's close, or drop, came first.

        An end that hears its hub only as it reads it hears it while this is awaited, so a host awaits it for as long as
        it is connected. A negotiated request reaches heard, whose optional immediate reply is sent on the same link."""
        ...

    async def close(self, closing: Closing) -> None:
        """End the connection with `closing`, unless it has ended already."""
        ...


class HubEnd(Protocol):
    async def receive(self) -> str | bytes | Closed:
        """The next frame the host sent, and once the connection has ended, how it ended, each time it is asked: after
        every frame the host sent before its own close, or a drop; at once, after the hub's own close, which reads no
        frame after it."""
        ...

    def close(self, closing: Closing) -> Awaitable[None]:
        """End the connection with `closing`, unless it has ended already."""
        ...


class Incoming[T](Protocol):
    def get(self) -> Awaitable[T]: ...


@runtime_checkable
class SendsRequests(Protocol):
    @property
    def detail_supported(self) -> bool: ...

    def request(self, frame: str) -> Awaitable[None]: ...


@runtime_checkable
class Directed(Protocol):
    @property
    def action_scope(self) -> str | None:
        """The negotiated action connection, or None on a peer that only reads and reports."""
        ...


@runtime_checkable
class Launches(Protocol):
    @property
    def launch_scope(self) -> str | None: ...


@runtime_checkable
class NamesSessions(Protocol):
    @property
    def naming_scope(self) -> str | None: ...


class Ending:
    """[LAW:one-source-of-truth] how one connection ended: set once, by whichever end ended it first, and read by both."""

    def __init__(self) -> None:
        self._closed: asyncio.Future[Closed] = asyncio.get_running_loop().create_future()

    def end(self, closed: Closed) -> bool:
        """End the connection as `closed`, unless it has ended already: whether this ended it."""
        if self._closed.done():
            return False
        self._closed.set_result(closed)
        return True

    @property
    def closed(self) -> Closed | None:
        return self._closed.result() if self._closed.done() else None

    def wait(self) -> Awaitable[Closed]:
        return asyncio.shield(self._closed)


class InProcess:
    """One connection inside this process, by its two ends: frames are received in the order they were sent, and either
    end's close is heard by the other."""

    def __init__(
        self, *, detail_supported: bool = True, action_scope: str | None = None, launch_supported: bool = False, naming_supported: bool = False
    ) -> None:
        requests: asyncio.Queue[str | Closed] = asyncio.Queue()
        frames: asyncio.Queue[str | Closed] = asyncio.Queue()
        self._ending = Ending()
        self.host = _HostEnd(frames, requests, self._ending, action_scope, launch_supported, naming_supported)
        self.hub = _HubEnd(
            frames, requests, self._ending, detail_supported or action_scope is not None, action_scope, launch_supported, naming_supported
        )

    def drop(self, why: str) -> None:
        """End the connection with no close frame, as a network that fails between the two ends does: what was sent
        before it is received, then the drop."""
        self.host.ended_as(dropped(why))


class _HostEnd:
    def __init__(
        self,
        frames: asyncio.Queue[str | Closed],
        requests: asyncio.Queue[str | Closed],
        ending: Ending,
        action_scope: str | None,
        launch_supported: bool,
        naming_supported: bool,
    ) -> None:
        self.action_scope = action_scope
        self.launch_scope = action_scope if launch_supported else None
        self.naming_scope = action_scope if naming_supported else None
        self._incoming: Incoming[str | Closed] = requests
        self._requests = requests
        self._frames = frames
        self._ending = ending

    async def send(self, frame: str) -> None:
        if (closed := self._ending.closed) is not None:
            raise Ended(closed)
        self._frames.put_nowait(frame)

    async def ended(self, heard: Callable[[str], str | None] | None = None, /) -> Closed:
        if heard is None:
            return await self._ending.wait()
        while self._ending.closed is None:
            frame = await self._incoming.get()
            if isinstance(frame, Closed):
                return frame
            if self._ending.closed is None:
                if (reply := heard(frame)) is not None:
                    self._frames.put_nowait(reply)
        return await self._ending.wait()

    async def close(self, closing: Closing) -> None:
        self.ended_as(closed_by(closing))

    def ended_as(self, closed: Closed) -> None:
        if self._ending.end(closed):
            # Received after every frame sent before it.
            self._frames.put_nowait(closed)
            self._requests.put_nowait(closed)


class _HubEnd:
    def __init__(
        self,
        frames: asyncio.Queue[str | Closed],
        requests: asyncio.Queue[str | Closed],
        ending: Ending,
        detail_supported: bool,
        action_scope: str | None,
        launch_supported: bool,
        naming_supported: bool,
    ) -> None:
        self.detail_supported = detail_supported
        self.action_scope = action_scope
        self.launch_scope = action_scope if launch_supported else None
        self.naming_scope = action_scope if naming_supported else None
        self._requests = requests
        self._frames = frames
        self._ending = ending
        self._closed_here = False

    async def request(self, frame: str) -> None:
        if (closed := self._ending.closed) is not None:
            raise Ended(closed)
        self._requests.put_nowait(frame)

    async def receive(self) -> str | Closed:
        closed = self._ending.closed
        if closed is not None and (self._closed_here or self._frames.empty()):
            return closed
        return await self._frames.get()

    async def close(self, closing: Closing) -> None:
        if self._ending.end(closed_by(closing)):
            self._closed_here = True
            # A receive waiting on the next frame is handed the close: no frame is waiting before it.
            self._frames.put_nowait(closed_by(closing))
            self._requests.put_nowait(closed_by(closing))
