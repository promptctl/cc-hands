"""Direct invitations never wait for Tailscale, and every link spends the same code."""

import ssl
from datetime import timedelta

import pytest

from hands.core.bearer import bearer
from hands.virtualclock import VirtualClock
from hands.voice.pairing import Invitation, Paired
from hands.voice.phoneaddress import Tailnet
from hands.voice.wifi import Unavailable, Wifi


def test_alternative_networks_share_one_grant_even_if_the_mac_moves() -> None:
    clock = VirtualClock()
    addresses = ["192.168.1.20", "10.0.0.7"]
    wifi = Wifi(clock, addresses=lambda: addresses)
    lan = wifi.offer(47616)
    assert isinstance(lan, Invitation)
    assert lan.link == f"https://192.168.1.20:47616/#{lan.code}"
    assert wifi.offer(47616) == lan
    addresses.reverse()
    reordered = wifi.offer(47616)
    assert isinstance(reordered, Invitation)
    assert reordered.links == lan.links[::-1]
    addresses[:] = ["10.0.0.8"]
    new = wifi.offer(47616)
    assert isinstance(new, Invitation)
    assert wifi.pairing.redeem(bearer(lan.code)) is None
    assert new.address == "https://10.0.0.8:47616"
    chain = Tailnet("mac.ts.net", ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER), clock.wall() + timedelta(minutes=1))
    wifi.served = lambda: chain
    both = wifi.offer(47616)
    assert isinstance(both, Invitation)
    assert both.links == (f"https://mac.ts.net:47616/#{both.code}", f"https://10.0.0.8:47616/#{both.code}")
    assert both.reference == new.reference
    assert both.expires == new.expires
    grant = wifi.pairing.redeem(bearer(new.code))
    assert grant is not None
    addresses.clear()
    clock.advance(60)
    assert wifi.offer(47616) == Paired(both.reference)
    assert wifi.pairing.revoke(both.reference) is grant
    assert not grant.active
    with pytest.raises(Unavailable, match="Wi-Fi"):
        _ = wifi.offer(47616)
    wifi.stop()
    with pytest.raises(Unavailable, match="changed"):
        _ = wifi.offer(47616)


def test_an_expired_tailnet_certificate_leaves_the_lan_available() -> None:
    clock = VirtualClock()
    wifi = Wifi(clock, addresses=lambda: ["192.168.1.2"])
    chain = Tailnet("old.ts.net", ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER), clock.wall())
    wifi.served = lambda: chain
    result = wifi.offer(443)
    assert isinstance(result, Invitation)
    assert result.links == (f"https://192.168.1.2:443/#{result.code}",)
