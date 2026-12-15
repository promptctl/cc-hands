"""Each session's overlay, kept in the home, one file per session, so it outlives the daemon.

The daemon reads a session's file each time something it said is routed, and holds no copy [LAW:one-source-of-truth],
so a change is heard from the next thing the session says.
"""

import asyncio
import os
import tempfile
from asyncio import to_thread
from collections.abc import Awaitable, Mapping
from dataclasses import dataclass
from typing import get_args

from hands.core.attention import DEFAULT, Overlay
from hands.core.session import SessionId
from hands.sessions.home import Home
from hands.sessions.payload import Rejected

# [LAW:parse-dont-validate] an overlay's name as its file holds it, read to the Overlay it names.
_OVERLAYS: Mapping[str, Overlay] = {overlay: overlay for overlay in get_args(Overlay)}


@dataclass(frozen=True)
class Overlays:
    home: Home

    def of(self, session: SessionId) -> Overlay:
        """The session's overlay; the default where it was never set."""
        path = self.home.overlay(session)
        try:
            # Bytes, not text: a file edited by hand can hold anything, and whatever is not an overlay is refused alike.
            written = path.read_bytes().strip()
        except FileNotFoundError:
            return DEFAULT
        match _OVERLAYS.get(written.decode(errors="replace")):
            case None:
                raise Rejected(f"{path} says {written!r}, which is no overlay")
            case overlay:
                return overlay

    def set(self, session: SessionId, to: Overlay) -> None:
        path = self.home.overlay(session)
        path.parent.mkdir(parents=True, exist_ok=True)
        # [LAW:no-ambient-temporal-coupling] written beside and renamed into place, so the daemon never reads half a file;
        # each write stages under a name of its own, so two at once for one session cannot rename each other's away.
        descriptor, staging = tempfile.mkstemp(dir=path.parent, prefix=f".{session}.")
        with os.fdopen(descriptor, "w") as staged:
            staged.write(f"{to}\n")
        os.replace(staging, path)

    def change(self, session: SessionId, to: Overlay) -> bool:
        """Repeating a choice leaves any results waiting for that choice intact."""
        try:
            if self.of(session) == to:
                return False
        except Rejected:
            # An explicit choice replaces an unreadable value.
            pass
        self.set(session, to)
        return True


class Watches:
    """Order each session's durable choices relative to accepted Stops on the registry's loop."""

    def __init__(self) -> None:
        self._writing = asyncio.Lock()
        self._revisions: dict[SessionId, int] = {}

    def revision(self, session: SessionId) -> int:
        return self._revisions.get(session, 0)

    def change(self, files: Overlays, session: SessionId, to: Overlay) -> Awaitable[None]:
        # [LAW:no-ambient-temporal-coupling] A cancelled tool can leave a rename in flight.
        # Its owner must still publish the change before another write takes its place.
        async def commit() -> None:
            async with self._writing:
                if await to_thread(files.change, session, to):
                    self._revisions[session] = self.revision(session) + 1

        pending: Awaitable[None] = commit()
        return asyncio.shield(pending)

    def read(self, files: Overlays, session: SessionId) -> Awaitable[Overlay]:
        # A newly renamed file belongs to the revision published when its writer leaves.
        async def snapshot() -> Overlay:
            async with self._writing:
                return await to_thread(files.of, session)

        return snapshot()
