"""The startup check shuts down connections as soon as Claude finishes."""

import asyncio
import errno
from typing import override

from hands.sessions import wide
from hands.sessions.connect import _piped, _Side
from hands.virtualclock import VirtualClock


class Disconnected(asyncio.Transport):
    closed = False

    @override
    def can_write_eof(self) -> bool:
        return True

    @override
    def write_eof(self) -> None:
        raise OSError(errno.ENOTCONN, "Socket is not connected")

    @override
    def close(self) -> None:
        self.closed = True

    @override
    def is_closing(self) -> bool:
        return self.closed


async def test_peer_disconnected_before_half_close_ends_the_tunnel_and_names_the_peer() -> None:
    reader = asyncio.StreamReader()
    reader.feed_eof()
    transport = Disconnected()
    writer = asyncio.StreamWriter(transport, asyncio.StreamReaderProtocol(reader), reader, asyncio.get_running_loop())
    recorded: list[wide.WideEvent] = []
    with wide.unit("tunnel", recorded.append, wide.begun(VirtualClock())):
        await _piped(_Side("host", reader), _Side("client", writer), lambda _: None)
    assert transport.closed
    [event] = recorded
    assert event.facts["reset_by"] == "client"
    assert "Socket is not connected" in str(event.facts["reset"])
