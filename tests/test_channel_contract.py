"""The channel contract (channelcontract.py) held to `InProcess`: in `make check`."""

import pytest
from channelcontract import ChannelContract

from hands.sessions.channel import HostEnd, HubEnd, InProcess


class InProcessWorld:
    """Each connection one InProcess, by its two ends."""

    async def connected(self) -> tuple[HostEnd, HubEnd]:
        channel = InProcess()
        return channel.host, channel.hub


@pytest.fixture
def world() -> InProcessWorld:
    return InProcessWorld()


class TestInProcess(ChannelContract):
    pass
