"""What the Reporter and the Listener rely on of a connection between a host and its hub (hands.sessions.channel), as one
contract held to two parties: `InProcess`, in `make check` (test_channel_contract.py), and the websocket of
`hands.sessions.hostlink`, over TLS on loopback (test_hostlink.py, outside). The cases are written once, here, and each of
those modules runs all of them against its own `world`, so each asserts the same of both: that is what holds the
in-process connection, which the hub's own host reports over and every host test runs on, to the network's.

The host hears its end of each connection for as long as it is open, as the Reporter does, and the hub reads it, as the
Listener does: a websocket's close is answered by the end that reads it."""

import asyncio
from typing import Protocol

import pytest

from hands.sessions.channel import Ended, HostEnd, HubEnd
from hands.sessions.hostreport import CloseCode, Closed, Closing


class World(Protocol):
    async def connected(self) -> tuple[HostEnd, HubEnd]:
        """A connection newly made: its host's end, and its hub's."""
        ...


async def opened(world: World) -> tuple[HostEnd, HubEnd, asyncio.Future[Closed]]:
    """A connection newly made, and its host hearing it until it ends."""
    host, hub = await world.connected()
    return host, hub, asyncio.ensure_future(host.ended())


async def read(hub: HubEnd) -> list[str | bytes | Closed]:
    """Every frame the hub receives, and how the connection ended, last."""
    received: list[str | bytes | Closed] = []
    while not isinstance(frame := await hub.receive(), Closed):
        received.append(frame)
    return [*received, frame]


class Receiving:
    """A hub's end that says when a receive on it is under way.

    [LAW:no-ambient-temporal-coupling] set as the receive starts, which runs on to wait on the end below it before the
    task that set it yields: one woken by it finds that wait under way."""

    def __init__(self, hub: HubEnd) -> None:
        self._hub = hub
        self.under_way = asyncio.Event()

    async def receive(self) -> str | bytes | Closed:
        self.under_way.set()
        return await self._hub.receive()

    async def close(self, closing: Closing) -> None:
        await self._hub.close(closing)


class ChannelContract:
    """Subclassed with a `world` fixture of the World under test."""

    async def test_frames_are_received_in_the_order_sent_and_a_hosts_close_after_them(self, world: World) -> None:
        host, hub, hearing = await opened(world)
        reading = asyncio.ensure_future(read(hub))
        for frame in ("first", "second"):
            await host.send(frame)
        await host.close(Closing(CloseCode.GOING_AWAY, "the host's agent stopped"))
        assert await reading == ["first", "second", Closed(CloseCode.GOING_AWAY, "the host's agent stopped")]
        assert await hearing == Closed(CloseCode.GOING_AWAY, "the host's agent stopped")

    async def test_a_hubs_close_is_heard_by_its_host_and_read_by_the_hub_as_its_own(self, world: World) -> None:
        _, hub, hearing = await opened(world)
        await hub.close(Closing(CloseCode.STOPPED, "the hub stopped"))
        assert await hearing == Closed(CloseCode.STOPPED, "the hub stopped")
        assert await hub.receive() == Closed(CloseCode.STOPPED, "the hub stopped")

    async def test_frames_the_hub_has_not_read_as_it_closes_are_never_received(self, world: World) -> None:
        host, hub, hearing = await opened(world)
        for frame in ("first", "second"):
            await host.send(frame)
        await hub.close(Closing(CloseCode.UNENROLLED, "this host's enrollment was removed or made again"))
        assert await read(hub) == [Closed(CloseCode.UNENROLLED, "this host's enrollment was removed or made again")]
        assert await hearing == Closed(CloseCode.UNENROLLED, "this host's enrollment was removed or made again")

    async def test_a_hub_reading_as_it_closes_receives_its_own_close(self, world: World) -> None:
        _, hub, hearing = await opened(world)
        receiving = Receiving(hub)
        reading = asyncio.ensure_future(read(receiving))
        await receiving.under_way.wait()
        await hub.close(Closing(CloseCode.UNENROLLED, "this host's enrollment was removed or made again"))
        assert await reading == [Closed(CloseCode.UNENROLLED, "this host's enrollment was removed or made again")]
        assert await hearing == Closed(CloseCode.UNENROLLED, "this host's enrollment was removed or made again")

    async def test_once_ended_a_send_is_refused_saying_how_and_each_receive_says_how(self, world: World) -> None:
        host, hub, hearing = await opened(world)
        await hub.close(Closing(CloseCode.REPLACED, "a later connection from this host replaced this one"))
        closed = await hearing
        with pytest.raises(Ended) as refused:
            await host.send("late")
        assert refused.value.closed == closed
        assert [await hub.receive() for _ in range(3)] == [closed] * 3

    async def test_a_close_after_the_end_changes_nothing_of_how_it_ended(self, world: World) -> None:
        host, hub, hearing = await opened(world)
        reading = asyncio.ensure_future(read(hub))
        await host.close(Closing(CloseCode.GOING_AWAY, "the host's agent stopped"))
        assert await reading == [Closed(CloseCode.GOING_AWAY, "the host's agent stopped")]
        await hub.close(Closing(CloseCode.STOPPED, "the hub stopped"))
        await host.close(Closing(CloseCode.INTERNAL_ERROR, "too late"))
        assert (await hearing, await host.ended(), await hub.receive()) == (
            Closed(CloseCode.GOING_AWAY, "the host's agent stopped"),
        ) * 3
