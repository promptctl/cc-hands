"""What hands.sessions.hostlink's host end makes of what aiohttp hands it and raises, on stand-ins for aiohttp's own
objects: the orders and failures a socket on loopback cannot be made to show when a test asks. The real socket is
tests/test_hostlink.py's."""

import ssl
from pathlib import Path
from typing import cast

import aiohttp
import pytest
from aiohttp import WSMessage, WSMsgType
from aiohttp.client_reqrep import ConnectionKey

from hands.sessions.channel import Ended, HostEnd
from hands.sessions.delivery import NoAnswer, NotAdmitted
from hands.sessions.enrollment import HUB_PORT, HubAddress, Joined, Token, hub_identity
from hands.sessions.home import Home
from hands.sessions.hostlink import connect
from hands.sessions.hostreport import CloseCode, Closed, HostName, dropped
from hands.virtualclock import VirtualClock

# The connection a failed connect names, as aiohttp's connector keys it.
KEY = ConnectionKey("hub.local", HUB_PORT, True, True, None, None, None, None)


class Answered:
    """aiohttp's client session, as far as connect asks it: the websocket it made, or what making one raised."""

    def __init__(self, made: object) -> None:
        self._made = made

    async def ws_connect(self, *_args: object, **_kwargs: object) -> object:
        if isinstance(self._made, BaseException):
            raise self._made
        return self._made


class ClosedUnread:
    """A host's websocket the hub has closed, its close come and not yet read, as a send to it is reset."""

    protocol: str | None = None

    def __init__(self, code: int, reason: str) -> None:
        self._come = [WSMessage(WSMsgType.CLOSE, code, reason)]

    async def send_str(self, _frame: str) -> None:
        raise ConnectionResetError(54, "Connection reset by peer")

    async def receive(self) -> WSMessage:
        return self._come.pop(0)

    def exception(self) -> BaseException | None:
        return None


async def connected(tmp_path: Path, made: object) -> HostEnd | NotAdmitted | NoAnswer:
    clock = VirtualClock()
    joined = Joined(
        HubAddress("hub.local", HUB_PORT),
        HostName("studio"),
        Token("token"),
        hub_identity(clock, Home(tmp_path)).certificate,
    )
    return await connect(clock, cast(aiohttp.ClientSession, Answered(made)), joined, "0" * 32)


@pytest.mark.parametrize(
    ("code", "reason"), [(CloseCode.STOPPED, "the hub stopped"), (CloseCode.RESTARTING, "the hub is starting again")]
)
async def test_a_send_reset_as_the_hubs_close_comes_ends_as_that_close_says(
    tmp_path: Path, code: CloseCode, reason: str
) -> None:
    end = await connected(tmp_path, ClosedUnread(code, reason))
    assert not isinstance(end, NotAdmitted | NoAnswer)
    with pytest.raises(Ended) as ended:
        await end.send("{}")
    # Its close, not the drop the send found: a hub stopped on purpose leaves its host quiet.
    assert ended.value.closed == Closed(code, reason)


class Lost:
    """A host's websocket lost as a send to it waits, as aiohttp fails that send, its socket keeping no error of its own."""

    protocol: str | None = None

    async def send_str(self, _frame: str) -> None:
        raise ConnectionError("Connection lost")

    async def receive(self) -> WSMessage:
        return WSMessage(WSMsgType.CLOSED, None, None)

    def exception(self) -> BaseException | None:
        return None


async def test_a_send_that_finds_the_connection_lost_ends_it_as_a_drop_saying_what_the_send_met(tmp_path: Path) -> None:
    end = await connected(tmp_path, Lost())
    assert not isinstance(end, NotAdmitted | NoAnswer)
    with pytest.raises(Ended) as ended:
        await end.send("{}")
    assert ended.value.closed == dropped("the connection dropped: ConnectionError: Connection lost")


@pytest.mark.parametrize(
    ("raised", "seen"),
    [
        (aiohttp.ClientConnectorSSLError(KEY, ssl.SSLEOFError(8, "EOF occurred in violation of protocol")), NoAnswer),
        (
            aiohttp.ClientConnectorSSLError(KEY, ssl.SSLError(1, "[SSL: WRONG_VERSION_NUMBER] wrong version number")),
            NotAdmitted,
        ),
    ],
    ids=["cut short", "failed"],
)
async def test_a_handshake_the_hub_cut_short_is_no_answer_and_one_that_failed_is_a_refusal(
    tmp_path: Path, raised: BaseException, seen: type[NoAnswer | NotAdmitted]
) -> None:
    assert isinstance(await connected(tmp_path, raised), seen)
